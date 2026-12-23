"""Admitted native reference worker for one reviewed WildChat request stream.

This module never starts itself, grants a lease or marks a smoke test passed.
The independent controller must supply its own resource guard and frozen job.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

from .common import atomic_json, check_lease, read_json, sha_file
from .paper1600_system_worker import ROOT, MODEL_PATH, MODEL_REVISION, SCOPES, CATEGORIES, _read_rows, _verify_evaluation
from .paper1600_reference import order_sha256


def _need(ok, message):
    if not ok: raise ValueError(message)


def verify_smoke_owner(smoke, config_sha, source_identity):
    """A GPU worker's own success file is not proof of actual resource release."""
    from .paper1600_smoke_control import verify_owner
    path = ROOT/'smoke'/'complete.json'
    _need(not path.is_symlink() and path.is_file() and read_json(path) == smoke,
          'Smoke input differs from the actual saved report')
    return verify_owner(config_sha, source_identity)


def preflight(job):
    """Check actual independently reviewed inputs and completed prerequisites."""
    scope = job.get('reference_scope')
    _need(scope in SCOPES, 'Invalid accuracy reference scope')
    cfg_path = Path(job.get('config_path', ''))
    _need(cfg_path == ROOT/'config.json' and not cfg_path.is_symlink() and cfg_path.is_file()
          and sha_file(cfg_path) == job.get('config_sha256'), 'Frozen config changed')
    config = read_json(cfg_path)
    _need(config.get('model_revision') == MODEL_REVISION and Path(job.get('model_path', '')) == MODEL_PATH,
          'Reference worker model identity differs')
    data = _verify_evaluation(config)
    _need(data.get('passed') is True, 'Independent input review is not complete')
    path = Path(job.get('rows_path', ''))
    rows = _read_rows(path)
    count, per_class = SCOPES[scope]
    _need(len(rows) == count and [r.get('category') for r in rows]
          == [name for name in CATEGORIES for _ in range(per_class)], 'Stream geometry/order differs')
    _need(data.get('streams', {}).get(scope, {}).get('rows_sha256') == sha_file(path)
          and sha_file(path) == job.get('rows_sha256'), 'Reviewed stream identity differs')
    ids = [r['id'] for r in rows]
    order = order_sha256(ids)
    _need(data['streams'][scope].get('order_sha256') == order
          and job.get('stream_id') == scope + ':' + order, 'Frozen stream order differs')
    _need(len({r['document_group'] for r in rows}) == len(rows), 'Evaluation source group repeats')
    audit_ids = job.get('audit_ids')
    expected_audits = ids if scope == 'ablation16' else []
    _need(audit_ids == expected_audits, 'Only the preselected 16-request audit stream may save vectors')
    old_path = ROOT/'old80_equivalence.json'; smoke_path = ROOT/'smoke'/'complete.json'
    for path, key in ((old_path, 'old80_sha256'), (smoke_path, 'smoke_sha256')):
        _need(not path.is_symlink() and path.is_file() and sha_file(path) == job.get(key),
              'Required completed prerequisite is missing or changed: ' + key)
    old, smoke = read_json(old_path), read_json(smoke_path)
    _need(old.get('passed') is True and old.get('requests') == 80
          and old.get('candidate_fallback_state_ids_equal') is True and old.get('cuda_initialized') is False
          and old.get('selection_sha256') == '8d1e57457d0f22f7fdd9490c58e37ff6bf0e948e08410094a308274342f4dd89',
          'Original local method equivalence is not complete')
    from .paper1600_source_manifest import verify as verify_sources
    source_identity = verify_sources(config)
    _need(smoke.get('passed') is True and smoke.get('config_sha256') == job['config_sha256']
          and smoke.get('old80_receipt_sha256') == job['old80_sha256']
          and smoke.get('source_identity') == source_identity and smoke.get('model_revision') == MODEL_REVISION
          and smoke.get('generation_equal') is True and smoke.get('native_gate_equal') is True
          and smoke.get('real_branch_residual_verified') is True
          and smoke.get('actual_cache_and_input_verified') is True
          and type(smoke.get('nonempty_decode_requests')) is int and smoke['nonempty_decode_requests'] >= 2
          and isinstance(smoke.get('requests'), list) and 2 <= len(smoke['requests']) <= 8
          and smoke.get('request_count') == len(smoke['requests']),
          'Actual native smoke is not bound to this run')
    sampled = smoke.get('sampled_gpu', {})
    _need(isinstance(sampled, dict) and type(sampled.get('sampled_peak_bytes')) is int
          and sampled['sampled_peak_bytes'] <= 24_000_000_000 and sampled.get('samples', 0) > 0,
          'Smoke has no valid sampled GPU memory evidence')
    main_path = Path(data.get('streams', {}).get('main', {}).get('path', ''))
    main_rows = _read_rows(main_path)
    _need([r.get('id') for r in smoke['requests']] == [r.get('id') for r in main_rows[:len(smoke['requests'])]],
          'Smoke did not use the first fixed main-stream requests')
    for record in smoke['requests']:
        n = record.get('decode_steps')
        _need(type(n) is int and 0 <= n <= 8 and record.get('route_checks') == n*26
              and record.get('residual_checks') == n*54 and record.get('cache_checks') == n+1
              and record.get('same_generation') is True and record.get('same_native_gate') is True
              and record.get('same_completed_expert_cache') is True, 'Smoke request coverage differs')
    verify_smoke_owner(smoke, job['config_sha256'], source_identity)
    from .paper1600_predictor_smoke_control import verify_owner as verify_predictor_smoke
    for arm in ('local', 'fate'):
        verify_predictor_smoke(arm, job['config_sha256'], source_identity)
    sources = job.get('source_sha256')
    _need(isinstance(sources, dict) and sources == config['source_sha256'],
          'The job must use the complete frozen scientific source inventory')
    for name, expected in sources.items():
        p = Path(name)
        _need(p.is_absolute() and p.resolve().is_relative_to(Path('/opt/moe/project').resolve())
              and not p.is_symlink() and p.is_file() and sha_file(p) == expected,
              'Reference source changed: ' + str(name))
    for name in ('paper1600_reference_worker.py', 'paper1600_accuracy_stream.py',
                 'paper1600_accuracy.py', 'paper1600_capture.py', 'paper1600_capture_live.py',
                 'paper1600_reference.py', 'paper1600_checkpoint.py', 'paper1600_sealed_bank.py'):
        _need(str(Path('/opt/moe/project/moe_am')/name) in sources, 'Reference source missing: ' + name)
    return rows, order, audit_ids


def run(job, guard):
    """Run one complete reference stream using the real model and pinned bank."""
    import torch
    from . import paper1600_accuracy_stream, paper1600_cache, paper1600_capture_live, paper1600_model, paper1600_sealed_bank
    from .paper1600_prefill import installed as prefill_installed
    from . import prefetch_p75_cache as capacity, cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .prefetch_native_h2d import installed as native_h2d, load as h2d_load
    from .prefetch_transfer_finish import installed as transfer_finish
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_runtime_capture import installed as native_export
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .coarse_replay import context
    from .paper1600_fate import ScoredFateGate
    from .paper1600_local import StreamHistory26
    from .wildchat_ready_cpu import load as scored_load
    from .cache_ablation_gpu import _apply_precision
    from .paper_wildchat_supervisor import budget

    _need(callable(guard) and bool(job.get('lease_path')), 'An active business lease is required')
    _need(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
          'Fixed Torch runtime and one CPU thread are required')
    check_lease(job['lease_path']); guard(); budget(0)
    rows, order, audit_ids = preflight(job)
    scope = job['reference_scope']
    records = {r['id']: {k:r[k] for k in ('id','category','document_group','prompt')} for r in rows}
    metadata = {r['id']: {'input_ids':r['input_ids']} for r in rows}
    def external_guard(): guard(); check_lease(job['lease_path'])
    _apply_precision(torch)
    ctx = memory_guard = None
    with ExitStack() as stack:
        banks, _, _, _, _ = stack.enter_context(paper1600_sealed_bank.load_banks(guard=external_guard, budget=budget))
        arrays, coordinates, _ = banks['candidate']
        gate, matcher, provider = context(str(MODEL_PATH))
        history = StreamHistory26(arrays, coordinates, (gate, matcher, provider), lease=job['lease_path'],
                                  scored_module=scored_load(), bindings={
                                      'model_revision':MODEL_REVISION,
                                      'source_revision':'264a684493dd7740541fa23a5310580a86b6f609',
                                      'coarse_sha256':sha_file(paper1600_sealed_bank.SAMPLED/'selection/selection.json')})
        fate_gate = ScoredFateGate({layer:gate.layers[layer][1] for layer in range(1, 27)})
        h2d = h2d_load()
        stack.enter_context(capacity.memory_target()); stack.enter_context(paper1600_cache.installed())
        stack.enter_context(cache_binding())
        memory_guard = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit,
            job['lease_path'], interval=.5, stale_after=3.,
            fault_path=ROOT/'accuracy'/scope/'memory_fault.json').start()
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, _ = paper1600_model.build(
                    job, memory_guard, arm='demand', records=records, metadata=metadata)
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            def capture(row):
                external_guard()
                with execution('demand', torch), shared(), ExitStack() as scopes:
                    scopes.enter_context(prefill_installed())
                    scopes.enter_context(native_h2d(ctx, module=h2d))
                    scopes.enter_context(transfer_finish(True)); scopes.enter_context(cache_fast(True))
                    scopes.enter_context(hotpath(True)); scopes.enter_context(native_export())
                    scopes.enter_context(compute.installed(audit=False))
                    out = paper1600_capture_live.capture(ctx, layout, plan, cap, move, memory_guard, row)
                    compute.validate(out['decode_steps'])
                    return out
            def progress(value):
                if value['completed'] % 5 == 0 or value['completed'] == value['total']:
                    external_guard(); budget(1 << 14)
                    atomic_json(ROOT/'accuracy'/scope/'progress.json', value)
            return paper1600_accuracy_stream.run(ROOT/'accuracy'/scope, rows, scope=scope,
                history=history, fate_gate=fate_gate, engine=ctx.expert_slot_engine, capture=capture,
                audit_ids=audit_ids, binding={'config_sha256':job['config_sha256'],
                    'rows_sha256':job['rows_sha256'], 'old80_sha256':job['old80_sha256'],
                    'smoke_sha256':job['smoke_sha256'], 'source_sha256':job['source_sha256']},
                guard=external_guard, budget=budget, progress=progress)
        finally:
            import sys
            from .paper1600_cleanup import close_resources
            close_resources(ctx, memory_guard, sys.exception(), close_slots=close_persistent_slots)


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    job_path = Path(args.job)
    _need(not job_path.is_symlink() and job_path.is_file()
          and job_path.resolve().is_relative_to((ROOT/'jobs').resolve()), 'Unsafe reference job path')
    job = read_json(job_path)
    check_lease(job.get('lease_path'))
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch
    torch.set_num_threads(1)
    result = run(job, lambda: check_lease(job['lease_path']))
    receipt = result['reference']
    print(json.dumps({'passed':receipt['passed'], 'reference_scope':receipt['reference_scope'],
                      'request_count':receipt['request_count'], 'stream_id':receipt['stream_id']}), flush=True)


if __name__ == '__main__': main()
