"""Real per-arm request stream; called only by an admitted GPU supervisor.

All reference flows are separately sealed.  This worker never requests its
own platform lease, downloads a model, or changes another service.  Importing
it does not import Torch, allocate GPU memory, or start a thread.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from .common import atomic_json, check_lease, read_json, sha_file

ROOT = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1')
SCOPES = {'main': (1600, 200), 'repeat80': (80, 10), 'ablation16': (16, 2)}
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary', 'translation', 'planning', 'chat')
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
MODEL_PATH = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _restore_system_checkpoint(arm, folder, end, ctx, stream_id, observe):
    """Restore real fine/expert state or propagate the first failure."""
    if arm == 'local':
        from . import paper1600_checkpoint
        out = paper1600_checkpoint.restore(folder, ctx.cpu_history, ctx.expert_slot_engine,
                                           observe=observe)
        _need(out['stream_position'] == end, 'Fine restore position differs')
        return
    _need(arm in ('demand', 'fate'), 'Invalid restore arm')
    out = read_json(Path(folder)/'checkpoint.json')
    _need(out.get('schema') == 'paper1600-expert-checkpoint-v1' and out.get('arm') == arm
          and out.get('stream_id') == stream_id and out.get('position') == end,
          'Expert checkpoint identity differs')
    ctx.expert_slot_engine.restore_checkpoint(out['expert'], observe=observe)


def _read_rows(path):
    path = Path(path)
    _need(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to((ROOT/'inputs').resolve()),
          'Stream input must be a regular file under this experiment inputs directory')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return rows


def _verify_evaluation(config):
    try:
        from . import paper1600_data_seal as data
    except ImportError as error:
        raise ValueError('Verified human review and independent-data verifier are not yet available') from error
    verifier = getattr(data, 'lightweight_verify', None)
    _need(callable(verifier), 'Verified human review and independent-data verifier are not yet available')
    return verifier(config)


def preflight(job):
    """Reject missing or cross-order accuracy references before GPU assembly."""
    scope, arm = job.get('reference_scope'), job.get('arm')
    _need(scope in SCOPES and arm in ('demand', 'local', 'fate'), 'Invalid stream scope or arm')
    config_path = Path(job.get('config_path', ''))
    _need(config_path == ROOT/'config.json' and not config_path.is_symlink() and config_path.is_file()
          and sha_file(config_path) == job.get('config_sha256'), 'Frozen scientific configuration is missing or changed')
    config = read_json(config_path)
    _need(isinstance(config, dict) and config.get('model_revision') == MODEL_REVISION,
          'Frozen configuration does not name the fixed model revision')
    from .paper1600_source_manifest import verify as verify_sources
    source_identity = verify_sources(config)
    from .paper1600_reference_worker import verify_smoke_owner
    from .paper1600_predictor_smoke_control import verify_owner as verify_predictor_smoke
    smoke_path = ROOT/'smoke'/'complete.json'
    _need(not smoke_path.is_symlink() and smoke_path.is_file(), 'Native smoke is missing')
    smoke = read_json(smoke_path)
    verify_smoke_owner(smoke, job['config_sha256'], source_identity)
    for predictor_arm in ('local', 'fate'):
        verify_predictor_smoke(predictor_arm, job['config_sha256'], source_identity)
    # The data team owns the independent review / duplicate-audit schema.
    # Do not infer approval from a caller-provided checksum or a boolean.
    evidence = _verify_evaluation(config)
    _need(isinstance(evidence, dict) and evidence.get('passed') is True,
          'Frozen data review and independence evidence failed')
    _need(Path(job.get('model_path', '')) == MODEL_PATH and MODEL_PATH.is_dir(), 'Fixed local DeepSeek checkpoint is missing')
    run_id = job.get('run_id')
    _need(isinstance(run_id, str) and re.fullmatch(r'[a-z0-9_-]{1,64}', run_id), 'Invalid run ID')
    cold = job.get('cold', False)
    _need(type(cold) is bool and (not cold or scope == 'ablation16'), 'Unexpected cold-cache policy')
    path = Path(job['rows_path'])
    rows = _read_rows(path)
    evaluation_sha = evidence.get('evaluation_sha256')
    _need(isinstance(evaluation_sha, str) and len(evaluation_sha) == 64,
          'Verified evaluation identity is missing')
    scope_identities = evidence.get('streams')
    _need(isinstance(scope_identities, dict) and isinstance(scope_identities.get(scope), dict)
          and scope_identities[scope].get('rows_sha256') == sha_file(path),
          'Stream is not bound to the independently reviewed evaluation')
    _need(isinstance(job.get('rows_sha256'), str) and sha_file(path) == job['rows_sha256'],
          'Frozen stream JSONL identity changed')
    count, per_category = SCOPES[scope]
    _need(len(rows) == count, 'Frozen request count differs')
    expected_categories = [c for c in CATEGORIES for _ in range(per_category)]
    _need([r.get('category') for r in rows] == expected_categories, 'Stream category order differs')
    for r in rows:
        _need(all(isinstance(r.get(k), str) and r[k] for k in ('id', 'category', 'document_group', 'prompt'))
              and isinstance(r.get('input_ids'), list) and 1 <= len(r['input_ids']) <= 512
              and all(type(v) is int and v >= 0 for v in r['input_ids']), 'Invalid frozen request')
    ids = [r['id'] for r in rows]
    _need(len(set(ids)) == len(ids) and len({r['document_group'] for r in rows}) == len(rows),
          'Repeated request or source group')
    order_sha = hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    _need(scope_identities[scope].get('order_sha256') == order_sha,
          'Stream order is not bound to independently reviewed data')
    stream_id = scope + ':' + order_sha
    _need(job.get('stream_id') == stream_id and job.get('order_sha256') == order_sha,
          'Job identity does not describe the actual stream order')
    refroot = ROOT/'accuracy'/scope
    complete_path = refroot/'complete.json'
    _need(not complete_path.is_symlink() and complete_path.is_file()
          and sha_file(complete_path) == job.get('reference_complete_sha256'),
          'A frozen complete reference flow is required')
    done = read_json(complete_path)
    _need(done.get('passed') is True and done.get('reference_scope') == scope
          and done.get('stream_id') == stream_id and done.get('order_sha256') == order_sha
          and done.get('request_count') == count, 'Reference completion belongs to a different stream')
    stream_cfg_path = refroot/'stream.json'
    _need(not stream_cfg_path.is_symlink() and stream_cfg_path.is_file()
          and sha_file(stream_cfg_path) == done.get('stream_configuration_sha256'),
          'Reference stream binding file is missing or changed')
    reference_binding = done.get('scientific_binding')
    stream_cfg = read_json(stream_cfg_path)
    _need(isinstance(reference_binding, dict) and stream_cfg.get('binding') == reference_binding
          and reference_binding.get('config_sha256') == job['config_sha256']
          and reference_binding.get('reference_scope') == scope and reference_binding.get('order_sha256') == order_sha
          and reference_binding.get('rows_sha256') == job['rows_sha256']
          and reference_binding.get('smoke_sha256') == sha_file(smoke_path)
          and reference_binding.get('source_sha256') == config.get('source_sha256'),
          'Reference scientific data or source identity differs')
    metadata_hashes = done.get('request_metadata_sha256')
    _need(isinstance(metadata_hashes, dict) and set(metadata_hashes) == set(ids),
          'Reference completion must bind every request metadata file')
    metadata = {}
    from .paper1600_reference import request_folder
    for index, row in enumerate(rows):
        rid = row['id']
        folder = request_folder(refroot, rid, index, len(rows))
        path = folder/'metadata.json'
        _need(not folder.is_symlink() and not path.is_symlink() and path.is_file(), 'Missing reference metadata')
        _need(sha_file(path) == metadata_hashes[rid], 'Reference request metadata changed')
        m = read_json(path)
        _need(all(m.get(k) == row[k] for k in ('id', 'category', 'document_group', 'input_ids'))
              and m.get('reference_scope') == scope and m.get('stream_id') == stream_id
              and m.get('order_sha256') == order_sha and isinstance(m.get('generated_token_ids'), list)
              and isinstance(m.get('stop_reason'), str), 'Reference metadata identity differs')
        for name in ('local', 'fate'):
            pwc = folder/(name+'.pwc')
            _need(not pwc.is_symlink() and pwc.is_file() and sha_file(pwc) == m.get(name+'_pwc_sha256'),
                  'Missing or changed prediction reference ' + name)
        metadata[rid] = dict(m, _paper_reference_folder=str(folder))
    return rows, metadata, refroot, order_sha


def _reference_for(row, metadata, refroot, arm, torch):
    from .paper_wildchat_events import unpack
    folder = Path(metadata['_paper_reference_folder'])
    _need(folder.resolve().is_relative_to(refroot.resolve()) and not folder.is_symlink(),
          'Reference request folder escaped its frozen scope')
    tables = {}
    for name in ('local', 'fate'):
        path = folder/(name+'.pwc')
        _need(sha_file(path) == metadata[name+'_pwc_sha256'], 'Reference changed after preflight')
        rid, category, events = unpack(path.read_bytes())
        _need(rid == row['id'] and category == row['category'], 'Reference event identity differs')
        tables[name] = events
    local_rows, fate_rows = tables['local'], tables['fate']
    _need(len(local_rows) == len(fate_rows) and len(local_rows) % 26 == 0,
          'Reference event counts differ')
    _need(all(a['native_selected_experts'] == b['native_selected_experts']
              for a, b in zip(local_rows, fate_rows)), 'Methods have different native Gate labels')
    steps = len(local_rows)//26
    _need(steps == max(0, len(metadata['generated_token_ids'])-1), 'Native decode count differs from generation')
    labels = torch.tensor([e['native_selected_experts'] for e in local_rows], dtype=torch.int64).reshape(steps, 26, 6)
    events = tables[arm] if arm != 'demand' else []
    reference = {(e['decode_step'], e['target_layer']): dict(
        predicted_experts=e['predicted_experts'], candidate=e['candidate'],
        fallback_reason=e['fallback_reason'], candidate_source=e['candidate_source'],
        candidate_publish_seq=e['candidate_publish_seq'], legal_publish_cutoff=e['legal_publish_cutoff'],
        score=e['score']) for e in events}
    record = {k: row[k] for k in ('id', 'category', 'document_group', 'prompt')}
    record['expert_ids'] = labels
    return record, reference, local_rows


@contextmanager
def _prediction_timing(arm):
    """One CPU wall bracket around each original predictor call."""
    if arm == 'demand':
        yield []
        return
    from .coarse1000_layer1_eval import Request26
    from .paper1600_fate import FateRequest26
    cls = Request26 if arm == 'local' else FateRequest26
    original, events = cls.first, []
    def first(self, target, z):
        started = time.perf_counter_ns()
        try:
            return original(self, target, z)
        finally:
            events.append(dict(step=self.step, layer=target, core_ns=time.perf_counter_ns()-started))
    cls.first = first
    try:
        yield events
    finally:
        cls.first = original


def _atomic_bytes(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def _cpu_memory():
    """Request-boundary snapshots; ru_maxrss is the process cumulative peak."""
    import resource
    values = {'rss_bytes': None, 'pss_bytes': None,
              'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024}
    for path, key, field in (('/proc/self/status', 'VmRSS:', 'rss_bytes'),
                             ('/proc/self/smaps_rollup', 'Pss:', 'pss_bytes')):
        try:
            with open(path, encoding='ascii') as stream:
                row = next(line for line in stream if line.startswith(key)).split()
            values[field] = int(row[1])*1024
        except (OSError, StopIteration, ValueError, IndexError):
            pass
    return values


def _layer_summary(result, core):
    layers = defaultdict(lambda: dict(demand_ready_at_acquire=0, demand_inflight_at_acquire=0, demand_missing_at_acquire=0,
                                      demand_acquire_wall_ns=0, demand_transfer_sync_wall_ns=0,
                                      demand_copies=0, prefetch_copies=0,
                                      copy_stream_ms=0., predictions=0, prediction_core_ns=0,
                                      enqueue_to_ready_ns=0))
    for event in result.get('demand_events', []):
        if event.get('phase') != 'decode': continue
        item = layers[event['layer']]
        field = {'ready':'demand_ready_at_acquire', 'inflight':'demand_inflight_at_acquire', 'missing':'demand_missing_at_acquire'}.get(event['state_before_acquire'])
        if field is None: raise ValueError('Unknown native demand state')
        item[field] += 1; item['demand_acquire_wall_ns'] += event['acquire_wall_ns']
    for event in result.get('transfers', []):
        if event.get('model_sync_phase') == 'decode':
            layers[event['layer']]['demand_transfer_sync_wall_ns'] += event.get('model_sync_wall_ns', 0)
        if event.get('phase') != 'decode': continue
        item = layers[event['layer']]
        field = {'demand':'demand_copies', 'prefetch':'prefetch_copies'}.get(event['kind'])
        if field is None or event.get('gpu_stream_ms') is None: raise ValueError('Invalid physical copy record')
        item[field] += 1; item['copy_stream_ms'] += event['gpu_stream_ms']
    for event in result.get('prediction_events', []):
        item = layers[event['layer']]; item['predictions'] += 1
        item['enqueue_to_ready_ns'] += event['cpu_result_ready_ns'] - event['enqueued_ns']
    for event in core:
        layers[event['layer']]['prediction_core_ns'] += event['core_ns']
    return {str(k): dict(v) for k,v in sorted(layers.items())}


def _write_result(folder, index, row, result, *, native_events, budget):
    from .paper_wildchat_events import pack
    rid = row['id']; relative = 'requests/%04d' % index
    core = result.pop('_paper_core_timing')
    layers = _layer_summary(result, core)
    summary = {k: result.get(k) for k in ('request_id', 'arm', 'mode', 'decode_steps',
        'generated_token_ids', 'stop_reason', 'native_expert_sha256', 'decode_ms', 'prefill_ms',
        'text_ready_ms', 'tail_drain_ms', 'request_ms', 'gpu_allocated_bytes', 'gpu_reserved_bytes',
        'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')}
    summary.update(category=row['category'], document_group=row['document_group'], layers=layers,
                   uniform_gate_readiness='not measured; requires separate nonblocking diagnostic',
                   prefetch_usefulness='not measured; requires copy and consumption lifecycle diagnosis',
                   transfer_payload_bytes=17_301_504 * len(result.get('transfers', [])),
                   cpu_memory=result.get('_paper_cpu_memory'), gpu_sample=result.get('_paper_gpu_sample'),
                   pinned_memory=result.get('_paper_pinned_memory'),
                   timing_scope=('demand_acquire_wall_ns includes cache coordination; '
                       'demand_transfer_sync_wall_ns is owner-thread transfer synchronization; '
                       'copy_stream_ms is a GPU stream bracket, not pure DMA'))
    names = [relative+'/summary.json']
    predictions = result.get('prediction_events', [])
    if result['arm'] != 'demand':
        n = result['decode_steps']; _need(len(predictions) == len(core) == n*26, 'Incomplete CPU prediction timing')
        native = {(e['decode_step'], e['target_layer']): e['native_selected_experts'] for e in native_events}
        events = []
        times = []
        for p, t in zip(predictions, core):
            key = p['step'], p['layer']
            _need(key == (t['step'], t['layer']) and key in native, 'Prediction timing coordinates differ')
            events.append(dict(request_id=rid, category=row['category'], decode_step=key[0], target_layer=key[1],
                predicted_experts=p['ids'], native_selected_experts=native[key], candidate=p['candidate'],
                fallback_reason=p['fallback_reason'], candidate_source=p.get('candidate_source'),
                candidate_publish_seq=p.get('candidate_publish_seq'),
                legal_publish_cutoff=p.get('legal_publish_cutoff'), score=p.get('score')))
            times.append([key[0],key[1],t['core_ns'],p['enqueued_ns'],p['worker_started_ns'],p['cpu_result_ready_ns']])
        blob = pack(rid, row['category'], events); budget(len(blob)+(1 << 16))
        _atomic_bytes(folder/(relative+'/predictions.pwc'), blob); names.append(relative+'/predictions.pwc')
        payload = gzip.compress(json.dumps(times, separators=(',', ':')).encode(), mtime=0)
        budget(len(payload)+(1 << 16)); _atomic_bytes(folder/(relative+'/prediction_times.json.gz'), payload)
        names.append(relative+'/prediction_times.json.gz')
    budget(1 << 16); atomic_json(folder/(relative+'/summary.json'), summary)
    return names


def run(job, guard):
    """Execute a single pre-admitted GPU arm. Caller controls container lifetime."""
    import torch
    from . import paper1600_cache, paper1600_checkpoint, paper1600_live, paper1600_model, paper1600_stream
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
    from .history_bitwidth_native import load as matcher_load
    from .cpu_native_core import numpy_blas_provider
    from .prefetch_residual_native import load as residual_load
    from .wildchat_ready_cpu import load as scored_load
    from .wildchat_ready_schedule import installed as schedule_scope
    from .prefetch_full_policy import installed as full_policy
    from .wildchat_system_live import _prediction_scopes
    from .cache_ablation_gpu import _apply_precision
    from .paper_wildchat_supervisor import budget

    _need(callable(guard) and bool(job.get('lease_path')), 'An external live business lease is required')
    _need(job.get('model_revision') == MODEL_REVISION, 'Unexpected model revision')
    _need(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
          'Unexpected fixed experiment environment')
    check_lease(job['lease_path']); guard(); budget(0)
    rows, metadata, refroot, order_sha = preflight(job)
    arm, scope, cold = job['arm'], job['reference_scope'], job.get('cold', False)
    output = ROOT/'system'/scope/job['run_id']/arm
    _need(not output.is_symlink() and output.resolve().is_relative_to((ROOT/'system').resolve()), 'Unsafe output scope')
    identity = dict(config_sha256=job['config_sha256'], model_revision=MODEL_REVISION,
                    reference_complete_sha256=job['reference_complete_sha256'],
                    rows_sha256=job['rows_sha256'], order_sha256=order_sha,
                    stream_id=job['stream_id'], cold=cold,
                    cold_scope=('expert_slots_only; fine_history_remains_warm' if cold else 'none'))
    saved_records = {r['id']: {k:r[k] for k in ('id','category','document_group','prompt')} for r in rows}
    setup_metadata = {rid: dict(m) for rid,m in metadata.items()}
    started = time.perf_counter(); ctx = None; memory_guard = None; result = None
    _apply_precision(torch)
    matcher, provider, residual, scored, h2d = matcher_load(), numpy_blas_provider(), residual_load(), scored_load(), h2d_load()
    def external_guard():
        guard(); check_lease(job['lease_path'])
    def budget_guard(extra=0):
        external_guard(); budget(extra)
    from . import paper1600_sealed_bank
    with ExitStack() as stack:
        banks, _, _, _, _ = stack.enter_context(paper1600_sealed_bank.load_banks(
            guard=external_guard, budget=budget))
        arrays, coordinates, _ = banks['candidate']; banks.pop('baseline', None)
        bindings = dict(model_revision=MODEL_REVISION, source_revision='264a684493dd7740541fa23a5310580a86b6f609',
                        coarse_sha256=sha_file(paper1600_sealed_bank.SAMPLED/'selection/selection.json'))
        stack.enter_context(capacity.memory_target()); stack.enter_context(paper1600_cache.installed()); stack.enter_context(cache_binding())
        memory_guard = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit,
            job['lease_path'], interval=.5, stale_after=3.,
            fault_path=ROOT/'system'/scope/job['run_id']/(arm+'_memory_fault.json')).start()
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, setup = paper1600_model.build(
                    job, memory_guard, arm=arm, records=saved_records, metadata=setup_metadata,
                    arrays=arrays, coordinates=coordinates, matcher=matcher, provider=provider,
                    scored=scored, bindings=bindings)
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            setup.update(reference_scope=scope, stream_id=job['stream_id'], order_sha256=order_sha,
                         coarse_selection_sha256=bindings['coarse_sha256'], setup_seconds=time.perf_counter()-started,
                         cuda_sample_target_bytes=24_000_000_000, allocator_limit_bytes=22_000_000_000,
                         cold_scope=identity['cold_scope'])
            from .collector import json_native_info
            from .wildchat_oneahead_metadata import canonicalize_setup_keys
            budget_guard(1 << 20)
            setup_path=output/'setup'/(uuid.uuid4().hex+'.json')
            atomic_json(setup_path,json_native_info(canonicalize_setup_keys(setup)))
            setup_sha=sha_file(setup_path)
            # One small cache of references for the immediately active request.
            current = {}
            def run_one(row, index):
                external_guard()
                if cold and index:
                    ctx.expert_slot_engine.reset_stream()
                record, reference, native_events = _reference_for(row, metadata[row['id']], refroot, arm, torch)
                current.clear(); current['native_events'] = native_events
                with execution('demand' if arm == 'demand' else 'l1', torch), shared(), ExitStack() as scopes:
                    from .paper1600_prefill import installed as prefill_installed
                    scopes.enter_context(prefill_installed())
                    scopes.enter_context(native_h2d(ctx, module=h2d))
                    scopes.enter_context(transfer_finish(True)); scopes.enter_context(cache_fast(True))
                    scopes.enter_context(hotpath(True)); scopes.enter_context(native_export())
                    scopes.enter_context(compute.installed(audit=False))
                    if arm == 'local':
                        _prediction_scopes(scopes, ctx, residual)
                    elif arm == 'fate':
                        scopes.enter_context(full_policy(k=6, pipeline=True, score_order=False))
                    if arm != 'demand':
                        scopes.enter_context(schedule_scope(enabled=True, score_order=True, gate_budget=False, copy_cap=2))
                    with _prediction_timing(arm) as timing:
                        result = paper1600_live.run(ctx, layout, plan, cap, move, memory_guard,
                            record, metadata[row['id']], arm=arm, maximum=65,
                            reference=None if arm == 'demand' else reference, audit=False)
                    result['_paper_core_timing'] = timing
                    result['shared_copy'] = compute.validate(result['decode_steps'])
                    result['_paper_cpu_memory'] = _cpu_memory()
                    result['_paper_pinned_memory'] = dict(
                        expert_master_bytes=setup['pinned_expert_bytes'],
                        common_input_bytes=setup['pinned_snapshot_bytes'],
                        first_layer_input_bytes=(ctx._paper1600_first_inputs.storage.untyped_storage().nbytes()
                                                 if hasattr(ctx, '_paper1600_first_inputs') else 0),
                        fate_input_bytes=(ctx.fate_pool.cpu.untyped_storage().nbytes()
                                          if arm == 'fate' else 0))
                    with memory_guard.lock:
                        result['_paper_gpu_sample'] = dict(
                            cumulative_device_peak_bytes=memory_guard.max_device_used_bytes,
                            samples=memory_guard.samples, hard_instantaneous_limit=False)
                return result
            def write_result(folder, index, row, result):
                return _write_result(folder, index, row, result, native_events=current['native_events'], budget=budget_guard)
            def save_checkpoint(folder, end):
                if arm == 'local':
                    return paper1600_checkpoint.save(folder, ctx.cpu_history, ctx.expert_slot_engine,
                        stream_position=end, stream_total=len(rows), random_state=None, budget=budget_guard)
                expert = ctx.expert_slot_engine.snapshot_metadata()
                _need(expert is not None, 'The last request did not retire its expert cache')
                path = folder/'checkpoint.json'; budget_guard(1 << 20)
                atomic_json(path, dict(schema='paper1600-expert-checkpoint-v1', arm=arm,
                    stream_id=job['stream_id'], position=end, expert=expert))
                return {'path': str(path), 'position': end}
            def restore_checkpoint(folder, end):
                _restore_system_checkpoint(arm, folder, end, ctx, job['stream_id'], memory_guard)
            def progress(value):
                budget_guard(1 << 14); atomic_json(output/'progress.json', value)
            result = paper1600_stream.run(output, rows, arm=arm, binding=identity, run_one=run_one,
                write_result=write_result, save_checkpoint=save_checkpoint, restore_checkpoint=restore_checkpoint,
                guard=external_guard, budget=budget, progress=progress)
            result.update(reference_scope=scope, stream_id=job['stream_id'], order_sha256=order_sha)
            return result
        finally:
            cleanup_started = time.perf_counter()
            import sys
            from .paper1600_cleanup import close_resources
            close_resources(ctx, memory_guard, sys.exception(), close_slots=close_persistent_slots)
            if result is not None:
                result['resource_cleanup_wall_seconds'] = time.perf_counter() - cleanup_started
                result['worker_from_setup_wall_seconds'] = time.perf_counter() - started
                result['attempt_setup_path'] = str(setup_path)
                result['attempt_setup_sha256'] = setup_sha
                result['timing_notes'] = ('Recovery and maintenance are reported separately; '
                    'previously sealed seal/cleanup comes from post-seal journals; a missing '
                    'journal makes those cumulative totals unknown. Journal publication is excluded. '
                    'Supervisor measures whole-process lifetime.')
                budget(1 << 14)
                atomic_json(output/'attempt_timing'/(uuid.uuid4().hex+'.json'), result)
