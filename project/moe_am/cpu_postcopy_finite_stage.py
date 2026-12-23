"""Explicit CPU-only proof/quiet timing for the two route finite predicates.

Only the NEW native executes the full50 accuracy replay. The original complete
FirstComplete event fingerprints and sealed Postcopy request aggregates are
read-only references; an old80k numerical run is never repeated. Quiet timing
remeasures both Postcopy implementations, sharing one history and one pageable
input store with sequential request/online state. This is not a pinned/DMA,
actor, model or end-to-end proof. Import performs no work and imports no Torch.
"""
from pathlib import Path
from unittest.mock import patch
import gc
import hashlib
import json
import resource
import statistics
import time
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import cpu_postcopy_complete_stage as retained

ROOT = Path('/opt/moe/data/results/deepseek_postcopy_finite_cpu_v1')
EX = Path('/opt/moe/data/execution/deepseek_postcopy_finite_cpu_v1')
PRIOR = retained.ROOT
PRIOR_EX = retained.EX
MODEL = retained.MODEL
TARGETS = retained.TARGETS
METHODS = ('postcopy', 'finite')
FILES = ('moe_am/cpu_postcopy_finite.py', 'moe_am/cpu_postcopy_finite.cpp',
         'moe_am/cpu_postcopy_finite_stage.py', 'tests/test_cpu_postcopy_finite.py',
         'tests/test_cpu_postcopy_finite_torch.py', 'tests/test_cpu_postcopy_finite_stage.py')
TESTS = ('tests.test_cpu_postcopy_finite', 'tests.test_cpu_postcopy_finite_torch',
         'tests.test_cpu_postcopy_finite_stage')
INDEPENDENT_SHA256 = '05dc84f93712c9ba30bd96382d9baf664dcfc70b0614d6f875a83c9c7b1ea3fe'
require = retained.require


def _memory():
    """Outside quiet walls: samples and a cumulative HWM, never phase peaks."""
    values = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('Rss', 'Pss'):
            values[key] = int(value.split()[0])*1024
    return dict(rss_bytes=values.get('Rss'), pss_bytes=values.get('Pss'),
        cumulative_process_max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        note='RSS/PSS are boundary samples. Process HWM is cumulative, includes preparation and cannot be attributed to one method or operation.')


def _accepted():
    """Bind the actual sealed old numerical proof without reexecuting it."""
    from .speculating_experts import usable
    complete = read_json(PRIOR/'complete.json')
    control = read_json(PRIOR/'control_config.json')
    final = read_json(PRIOR/'final_complete.json')
    release = read_json(PRIOR/'release_receipt.json')
    independent = read_json(PRIOR_EX/'independent/readback_v1.json')
    require(complete['passed'] and complete['requests'] == 50 and complete['events'] == 80000
        and complete['cuda_initialized'] is False and complete['baseline_verified_before_candidate']
        and complete['true_sources_unchanged'] and complete['storage_unchanged']
        and complete['common_input_store_geometry_only'] and complete['pinned_D2H_actor_model_verified'] is False,
        'Accepted original full50 Postcopy proof required; CPU geometry is not live pinned evidence')
    require(final['passed'] and final['CPU_only'] and final['candidate_eligible_for_live_smoke']
        and final['identity'] == release['identity'] == control['identity']
        and final['independent_sha256'] == sha_file(PRIOR_EX/'independent/readback_v1.json') == INDEPENDENT_SHA256
        and independent['passed'] and independent['exit0_nonOOM_released']
        and independent['geometry_only'] and not independent['production_pinned_D2H_actor_model_verified']
        and all(sha_file(p) == wanted for p, wanted in final['files'].items()),
        'Sealed original Postcopy final/source/independent scope changed')
    attempt = Path(release['attempt'])
    require(release['passed'] and release['output_sha256'] == sha_file(PRIOR/'complete.json')
        and release['worker_sha256'] == sha_file(PRIOR/'worker_complete.json')
        and release['terminal_sha256'] == sha_file(attempt/'terminal.json')
        and release['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, False),
        'Accepted original Postcopy CPU worker exit/release changed')
    sources = {str(p): sha_file(p) for p in (PRIOR/'complete.json', PRIOR/'config.json',
        PRIOR/'control_config.json', PRIOR/'final_complete.json', PRIOR/'release_receipt.json',
        PRIOR_EX/'independent/readback_v1.json', PRIOR_EX/'native/build.json')}
    return complete, read_json(PRIOR/'config.json'), sources, control['data_files']


def _sealed_postcopy(rid, accepted):
    require(rid.startswith('gsm8k:test:') and rid.rsplit(':', 1)[1].isdigit(), 'Canonical original GSM8K ID required')
    path = PRIOR/'postcopy'/(rid.replace(':', '_')+'.json')
    marker = read_json(path)
    require(accepted['request_receipts']['postcopy:'+rid] == sha_file(path)
        and marker['passed'] and marker['identity'] == accepted['identity'] and marker['request_id'] == rid
        and marker['result']['events'] == 1600 and len(marker['result']['commits']) == 64,
        'Original Postcopy aggregate marker identity changed')
    return marker, path


def _load_current(descriptor):
    from .five_core_evaluation import load_request_record
    return load_request_record(descriptor)


def _accuracy(history, records, store, lease, *, accepted, accepted_data, root, identity, budget):
    """One new80k run, exact per-event fingerprints plus old aggregate chains."""
    from .cpu_cache_hold_stage import _bytes_sha
    from .cpu_direct_lookahead_stage import _truth_audit
    folder = Path(root)/'finite'
    folder.mkdir(parents=True, exist_ok=True)
    receipts, old_inputs, calls, inside = {}, {}, {}, {}
    chain = hashlib.sha256()
    inputs = 0
    memory = []
    for descriptor in sorted(records, key=lambda r: r['id']):
        check_lease(lease)
        budget(128 << 10)
        rid = descriptor['id']
        current = _load_current(descriptor)
        _truth_audit(current)
        old, old_path = _sealed_postcopy(rid, accepted)
        before = {k: _bytes_sha(current[k]) for k in ('a', 'ffn', 'router_residual', 'embeddings')}
        require(before == old['true_input_sha256'], 'Current real trajectory differs from accepted original Postcopy input')
        # This is the existing complete FIRST-COMPLETE event ledger, not a
        # fabricated Postcopy per-event ledger. Old Postcopy already proved
        # every event equal to it; its independent per-request chains bind that.
        sealed, first_receipt = retained._sealed(rid)
        first_folder = retained.PRIOR/'requests'
        first_files = (first_folder/(rid.replace(':', '_')+'.json'),
                       first_folder/(rid.replace(':', '_')+'.jsonl.gz'))
        require(all(accepted_data.get(str(p)) == sha_file(p) for p in first_files),
            'FirstComplete full event ledger must retain the original accepted Postcopy data identity')
        old_inputs.update({str(p): sha_file(p) for p in first_files})
        result = retained._episode(history, current, store, lease, candidate=True,
                                   sealed=sealed, expected=old['result'])
        require(result['commit_sha256'] == first_receipt['candidate']['commit_sha256']
            and before == {k: _bytes_sha(current[k]) for k in before},
            'Actual true source data, committed keys/value masks or original ledger changed')
        require(result['native_metadata']['before']['postcopy_native_metadata_bytes_estimate']
                == old['result']['native_metadata']['before']['postcopy_native_metadata_bytes_estimate'],
            'Finite predicate unexpectedly enlarged persistent native metadata')
        require(all(m['new_tensor_payload_bytes'] == m['new_gpu_storage_bytes'] == 0
                    and m['online_handle_capacity'] == 64*52 for m in result['native_metadata'].values()),
            'Finite predicate enlarged actual native payload or true-handle capacity')
        marker = folder/(rid.replace(':', '_')+'.json')
        atomic_json(marker, dict(passed=True, identity=identity, request_id=rid, result=result,
            true_input_sha256=before, sealed_postcopy_marker_sha256=sha_file(old_path),
            sealed_FirstComplete_events_sha256=first_receipt['events_sha256']))
        receipts[rid] = sha_file(marker)
        old_inputs[str(old_path)] = sha_file(old_path)
        chain.update(result['fingerprint_sha256'].encode())
        for k, value in result['actual_native_calls'].items():
            calls[k] = calls.get(k, 0)+value
        meta = result['native_metadata']['before_retirement']
        for k, value in meta.items():
            if k.startswith('actual_audit_'):
                inside[k] = inside.get(k, 0)+value
        inputs += result['input_vectors']
        del current, sealed, old
        memory.append(dict(request_id=rid, **_memory()))
        print(json.dumps(dict(stage='finite', requests=len(receipts), total=50)), flush=True)
    require(len(receipts) == 50 and inputs == 169600, 'New full50 actual53-source replay incomplete')
    require(calls == dict(first_complete=0, postcopy_predict=80000, finish_token=3200,
                         publish_completed=0, close_values=0, begin_token=3200, end_request=50),
        'Quiet references are not a repeated old accuracy run: actual new native boundary counts differ')
    wanted = dict(actual_audit_postcopy_calls=80000, actual_audit_residual_calls=80000,
        actual_audit_first_complete_calls=80000, actual_audit_finish_calls=3200,
        actual_audit_finite_batches=3150, actual_audit_finite_vectors=157500,
        actual_audit_real_input_vectors=169600)
    require(inside == wanted, 'Actual new native residual/first/finite50/source counts differ')
    require(chain.hexdigest() == accepted['actual_calls']['postcopy']['event_sha256'],
        'New full50 ordered request fingerprints differ from the sealed original Postcopy proof')
    return dict(passed=True, requests=50, events=80000, request_receipts=receipts,
        actual_native_calls=calls, actual_audit_internal_calls=inside,
        actual_ready_input_vectors=inputs, fingerprint_chain_sha256=chain.hexdigest(),
        sealed_postcopy_marker_inputs=old_inputs, memory_samples_after_requests=memory,
        old_accuracy_replayed=False, old_full50_replayed=False, reference_ledgers_reused=True,
        new_accuracy_native='finite',
        per_event_reference='Sealed FirstComplete event fingerprints, already proven equal by sealed Postcopy',
        per_request_reference='Sealed original Postcopy fingerprint/real-state/source/commit chains and all64 commits')


def _quiet(histories, records, store, lease, *, root, budget, ids):
    """Both arms use the exact Postcopy protocol, always candidate=True."""
    from .cpu_direct_lookahead_stage import _write_csv, _quantile
    from .prefetch_multihop_report import paired_interval
    records = {r['id']: r for r in records}
    rows, memory = [], []
    for repeat in range(3):
        for index, rid in enumerate(ids):
            check_lease(lease)
            budget(256 << 10)
            before = time.perf_counter_ns()
            current = _load_current(records[rid])
            load_ms = (time.perf_counter_ns()-before)/1e6
            order = METHODS if (repeat+index) % 2 == 0 else tuple(reversed(METHODS))
            for method in order:
                before = time.perf_counter_ns()
                retained._quiet_request(histories[method], current, store, lease, candidate=True, limit=8)
                warm_ms = (time.perf_counter_ns()-before)/1e6
                memory.append(dict(method=method, request_id=rid, round=repeat, boundary='after_warmup', **_memory()))
                events, tokens, wall, setup_us, reset_us = retained._quiet_request(
                    histories[method], current, store, lease, candidate=True)
                memory.append(dict(method=method, request_id=rid, round=repeat, boundary='after_measured_cleanup', **_memory()))
                rows.append(dict(request_id=rid, round=repeat, method=method, events=len(events),
                    trajectory_load_ms=load_ms, warmup_wall_ms=warm_ms,
                    input_store_reset_us=reset_us, request_initialization_us=setup_us,
                    cpu_ready_mean_us=statistics.mean(events)/1000,
                    cpu_ready_p50_us=_quantile(events, .5)/1000,
                    cpu_ready_p95_us=_quantile(events, .95)/1000,
                    token_wall_mean_ms=statistics.mean(tokens)/1e6,
                    predictor_request_wall_ms=wall/1e6,
                    request_with_initialization_ms=(wall+setup_us*1000)/1e6))
            del current
    require(len(rows) == 30, 'Fixed5×3×2 same-round Postcopy quiet runs required')
    path = Path(root)/'quiet.csv'
    _write_csv(path, rows)
    metrics = ('cpu_ready_mean_us', 'token_wall_mean_ms', 'predictor_request_wall_ms', 'request_with_initialization_ms')
    panels, pairs = {}, {}
    for method in METHODS:
        panels[method] = {k: statistics.mean(statistics.mean(r[k] for r in rows
            if r['method'] == method and r['request_id'] == rid) for rid in ids) for k in metrics}
    for key in metrics:
        values = [statistics.mean(r[key] for r in rows if r['method'] == 'finite' and r['request_id'] == rid)
                  -statistics.mean(r[key] for r in rows if r['method'] == 'postcopy' and r['request_id'] == rid) for rid in ids]
        mean, low, high = paired_interval(values, seed=17, repeats=2000)
        pairs[key] = dict(mean=mean, low=low, high=high, requests=5, bootstrap_repeats=2000, seed=17)
    return dict(passed=True, rows=30, rounds=3, request_ids=list(ids), panels=panels,
        finite_minus_postcopy=pairs, csv_sha256=sha_file(path),
        memory_samples_outside_timed_calls=memory,
        whole_request_contains_final_native_retirement_and_Python_cleanup=True,
        request_initialization_and_store_reset_separately_reported=True,
        scope='CPU-only post-input-ready IDs. Token includes common CPU packet copies, true residual and online commit. Whole CPU request includes cleanup; no pinned/D2H/actor/model performance is measured.')


def run_cpu_postcopy_finite(lease, *, root=ROOT, execution=EX, budget, benchmark_ids):
    import torch
    from . import cpu_postcopy_finite as candidate, cpu_postcopy_complete as original
    from .cpu_first_complete import FirstCompleteHistory
    from .cpu_background_inputs import load_inputs
    from .cpu_klook_core import history_type
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate
    from .prefetch_stable_cpu import compact_evidence
    from .cpu_direct_lookahead_stage import _default_finite, _inputs, _storage, _bank_sha
    from .cpu_cache_hold_stage import _history_sha, _bytes_sha
    require(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1
            and not torch.cuda.is_initialized() and gc.isenabled(), 'Fixed CPU1/default-autoGC/noCUDA within2CPU/4GiB worker required')
    root, execution = Path(root), Path(execution)
    check_lease(lease)
    budget(4 << 20)
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    gc_before = gc.isenabled(), gc.get_threshold()
    accepted, prior_config, prior_evidence, accepted_data = _accepted()
    before = time.perf_counter()
    candidate.build(execution/'native')
    compile_seconds = time.perf_counter()-before
    new, old = candidate.load(execution/'native'), original.load(PRIOR_EX/'native')
    with patch.object(candidate, 'load', return_value=new), patch.object(original, 'load', return_value=old):
        tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    require(tests.wasSuccessful() and not tests.skipped and tests.testsRun > 0,
        'Actual exhaustive BF16/native FP32/route fallback and stage contracts required')
    records, _, binding, precision, prior = load_inputs(dict(model_path=str(MODEL), lease_path=lease))
    require(len(records) == 50 and all(r['n_decode'] == 64 for r in records), 'Original50 full64D histories required')
    ids = tuple(benchmark_ids)
    require(len(ids) == len(set(ids)) == 5 and set(ids) <= {r['id'] for r in records}
            and list(ids) == prior_config['benchmark_ids'], 'Freeze the same original five quiet requests')
    sidecars = _inputs(records)
    matcher, projection = compact_evidence(True)
    _, finite_commit_evidence = _default_finite()
    gate = CpuGateBank.from_checkpoint(MODEL)
    before = time.perf_counter()
    base = history_type(1, 6, native_module=matcher)(records, CpuGammaGate(gate), lease_path=lease)
    histories = dict(postcopy=FirstCompleteHistory(base, old), finite=FirstCompleteHistory(base, new))
    setup_ms = (time.perf_counter()-before)*1000
    require(all(h.base is base and h.keys is base.keys and h.records is base.records and h.gate is base.gate
                for h in histories.values()), 'Both wrappers must borrow the one original history/key/gate bank')
    # One pageable CPU geometry only. Production adapters keep their original
    # genuine pinned validation; nothing here bypasses it with a fixture flag.
    store = torch.empty((64, 77, 2048), dtype=torch.bfloat16)
    store_before = retained._state(store)
    storage_before, raw_before, keys_before = _storage(base), _history_sha(base), _bank_sha(base)
    gate_before = {f'{l}:{n}': (retained._state(v), _bytes_sha(v))
                  for l, (g, w) in base.gate.layers.items() for n, v in (('gamma', g), ('weight', w))}
    project = Path(__file__).resolve().parent.parent
    sources = {str(project/name): sha_file(project/name) for name in FILES}
    cfg = dict(sources=sources, prior_evidence_sha256=prior_evidence,
        sealed_reference_data_files=accepted_data, source_binding=binding,
        precision=precision, prior=prior, sidecars=sidecars, projection=projection,
        unchanged_finite_commit=finite_commit_evidence,
        new_build_sha256=sha_file(execution/'native/build.json'),
        original_build_sha256=sha_file(PRIOR_EX/'native/build.json'), benchmark_ids=list(ids),
        history_records=50, history_capacity=64, targets=list(TARGETS),
        common_input_store=dict(shape=[64, 77, 2048], bytes=store.untyped_storage().nbytes(),
                                scope='One pageable stand-in; no production pinned or actual DMA proof'),
        correctness='New80k vs complete FirstComplete per-event ledger plus sealed original Postcopy aggregate chains; no old accuracy rerun.',
        performance='Both quiet arms are Postcopy Replay(candidate=True), same-round remeasurement.',
        gc_policy='original_default_auto_no_forced_collection',
        memory='Unique storage exact; RSS/PSS boundary samples and cumulative HWM only, no false per-method temporary peak claim.')
    cfg['identity'] = digest(cfg)
    path = root/'config.json'
    if path.exists():
        require(read_json(path) == json.loads(retained.encode(cfg)), 'Frozen finite-only CPU proof identity changed')
    else:
        atomic_json(path, cfg)
    memory = [dict(boundary='before_new_accuracy', **_memory())]
    with torch.inference_mode():
        proof = _accuracy(histories['finite'], records, store, lease, accepted=accepted, accepted_data=accepted_data,
                          root=root, identity=cfg['identity'], budget=budget)
        memory.append(dict(boundary='after_new_accuracy', **_memory()))
        require(_storage(base) == storage_before and _history_sha(base) == raw_before
            and _bank_sha(base) == keys_before and retained._state(store) == store_before,
            'Finite-only candidate mutated or replaced original history/key/store storage')
        require(gate_before == {f'{l}:{n}': (retained._state(v), _bytes_sha(v))
            for l, (g, w) in base.gate.layers.items() for n, v in (('gamma', g), ('weight', w))},
            'Finite-only candidate changed shared gamma or FP32 Gate')
        atomic_json(root/'equivalence_complete.json', dict(passed=True, identity=cfg['identity'], result=proof))
        budget()
        benchmark = _quiet(histories, records, store, lease, root=root, budget=budget, ids=ids)
        memory.append(dict(boundary='after_both_quiet_arms', **_memory()))
    require(_storage(base) == storage_before and _history_sha(base) == raw_before and _bank_sha(base) == keys_before
        and retained._state(store) == store_before and gate_before == {f'{l}:{n}': (retained._state(v), _bytes_sha(v))
        for l, (g, w) in base.gate.layers.items() for n, v in (('gamma', g), ('weight', w))}, 'Quiet changed original shared storage or input parameters')
    require((gc.isenabled(), gc.get_threshold()) == gc_before and not torch.cuda.is_initialized()
        and all(sha_file(p) == h for p, h in sources.items()),
        'Default automatic GC/noCUDA/source identity changed')
    result = dict(passed=True, identity=cfg['identity'], config_sha256=sha_file(path), tests=tests.testsRun,
        requests=50, events=80000, main_events=78750, cold_events=1250,
        old_accuracy_replayed=False, old_full50_replayed=False, reference_ledgers_reused=True,
        new_finite_accuracy=proof, request_receipts=proof['request_receipts'],
        actual_native_calls=proof['actual_native_calls'], actual_audit_internal_calls=proof['actual_audit_internal_calls'],
        actual_ready_input_vectors=proof['actual_ready_input_vectors'], benchmark=benchmark,
        shared_history_records=50, common_input_store_bytes=store.untyped_storage().nbytes(),
        original_unique_storage_inventory=storage_before, original_raw_sha256=raw_before, original_keys_sha256=keys_before,
        true_sources_unchanged=True, storage_unchanged=True, gate_unchanged=True, sequential_online_regions=True,
        new_GPU_storage_bytes=0, common_input_store_geometry_only=True, pinned_D2H_actor_model_verified=False,
        gc_policy='original_default_auto_no_forced_collection', actual_gc_threshold=list(gc_before[1]),
        memory_boundary_samples=memory,
        process_max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        isolated_temporary_RSS_peak_per_method=None,
        isolated_peak_unmeasured_reason='No extra sampling thread/profiler in quiet. Boundary RSS/PSS and cumulative process HWM do not isolate a native operation peak.',
        history_setup_ms=setup_ms, compile_seconds=compile_seconds,
        wall_seconds=time.perf_counter()-started, cuda_initialized=False,
        GPU_memory=None, GPU_memory_reason='CUDA never initialized; this stage makes no live DMA/model claim', at=now())
    atomic_json(root/'complete.json', result)
    budget()
    return result
