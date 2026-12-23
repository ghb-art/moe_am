"""Fresh WildChat native decode capture; no history selection or prediction.

The caller owns admission and process limits.  Importing this module is inert.
The existing demand LRU, native dispatch audit and request leases stay intact.
Only complete, SHA-bound request receipts are reusable after interruption.
"""
from contextlib import ExitStack
from pathlib import Path
import gc
import gzip
import hashlib
import io
import json
import os
import time
import uuid

from .common import check_lease, digest, now, read_json, sha_file

SCHEMA = 'wildchat-oneahead-native-compact-v1'
COORDINATES = ('decode_steps', 'input_token_ids', 'next_token_ids', 'absolute_positions')
AXES = dict(a=list(range(1, 27)), ffn=list(range(0, 26)),
            source_z1=1, expert_ids=list(range(1, 27)))
MAX_DECODE = 64
TEMP_LIMIT = 32 << 20
RECEIPT_LIMIT = 128 << 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def trace_stem(row):
    return hashlib.sha256(row['id'].encode()).hexdigest()[:24]


def _source_hashes():
    names = ('wildchat_oneahead_collect.py', 'wildchat_oneahead_data.py',
        'history_capture_v2.py', 'history_live_b.py', 'joint_collector.py',
        'joint_adapters.py', 'collector.py', 'adapters.py',
        'cpu_background_model.py', 'cpu_background_inputs.py',
        'prefetch_p75_cache.py', 'prefetch_fused_grid_cache.py',
        'layer_ahead_13g.py', 'layer_lru_13g_cache.py', 'cpu_shared_completion.py',
        'gamma_13g_dispatch_v2.py', 'local_prefetch_13g_runtime_v2.py')
    return {name: sha_file(Path(__file__).with_name(name)) for name in names}


def load_evaluation(experiment):
    """Consume the input-only human review, never publish or select requests."""
    from collections import Counter
    from .wildchat_oneahead_data import validate_row
    root = Path(experiment.ROOT)
    path, review_path = root/'inputs/evaluation.jsonl', root/'inputs/review_complete.json'
    require(path.is_file() and not path.is_symlink() and review_path.is_file()
            and not review_path.is_symlink(), 'Reviewed evaluation inputs are not published')
    review = read_json(review_path)
    require(review.get('finalized') is True and review.get('all_current_inputs_accepted') is True,
            'All80 inputs require explicit input-only review before collection')
    published = review.get('evaluation', {})
    require(Path(published.get('path', '')).resolve() == path.resolve()
            and published.get('sha256') == sha_file(path), 'Reviewed evaluation SHA changed')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    require(len(rows) == 80 and [r['id'] for r in rows] == review.get('selected_ids'),
            'Reviewed request identity/order changed')
    require(len({r['id'] for r in rows}) == len({r['document_group'] for r in rows}) == 80,
            'Repeated held-out request/group')
    require(Counter(r['category'] for r in rows) == Counter({c: 10 for c in experiment.CATEGORIES}),
            'Eight category quotas must remain10 each')
    for row in rows:
        validate_row(row)
        require(row.get('split') == 'oneahead_evaluation'
                and row.get('semantic_review_status') == 'accepted_input_only_review',
                'Unreviewed or wrong-split request')
    return rows, dict(path=str(path), sha256=sha_file(path),
        review_path=str(review_path), review_sha256=sha_file(review_path))


def _bits_equal(left, right):
    import torch
    return (left.dtype == right.dtype and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def validate_compact(arrays, count):
    import torch
    require(type(count) is int and 0 <= count <= MAX_DECODE, 'Invalid real decode count')
    fields = dict(a=(torch.bfloat16, (count, 26, 2048)),
        ffn=(torch.bfloat16, (count, 26, 2048)),
        source_z1=(torch.bfloat16, (count, 2048)),
        expert_ids=(torch.int64, (count, 26, 6)))
    fields.update({name: (torch.int64, (count,)) for name in COORDINATES})
    require(set(arrays) == set(fields), 'Compact field registry changed')
    for name, (dtype, shape) in fields.items():
        value = arrays[name]
        require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                and not value.requires_grad and value.dtype == dtype and tuple(value.shape) == shape,
                'Compact shape/dtype/device changed: '+name)
    require(arrays['decode_steps'].tolist() == list(range(count)), 'Real decode step order changed')
    require(arrays['next_token_ids'][:-1].tolist() == arrays['input_token_ids'][1:].tolist(),
            'Consumed/next Token alignment changed')
    if count:
        p = int(arrays['absolute_positions'][0])
        require(p >= 1 and arrays['absolute_positions'].tolist() == list(range(p, p+count)),
                'Absolute Token positions changed')
    ids = arrays['expert_ids']
    require(bool(((ids >= 0) & (ids < 64)).all())
            and not bool((ids.sort(dim=-1).values.diff(dim=-1) == 0).any()),
            'Native expert IDs must be distinct Top6 in0..63')
    return fields


def reconstruct_residuals(arrays, *, lease=None):
    """Reconstruct physical z1..26 with TWO native BF16 CPU additions."""
    import torch
    count = int(arrays['source_z1'].shape[0])
    validate_compact(arrays, count)
    current = arrays['source_z1']
    states = [current]
    for layer in range(1, 26):
        check_lease(lease)
        current = (current + arrays['ffn'][:, layer]) + arrays['a'][:, layer]
        require(current.dtype == torch.bfloat16, 'BF16 residual replay promoted dtype')
        states.append(current)
    return torch.stack(states, dim=1).contiguous()


def compact_native(native, *, lease=None):
    """Discard full z only AFTER every saved component reconstructs it exactly."""
    import torch
    count = int(native['a'].shape[0])
    for name in ('a', 'ffn', 'router_residual'):
        layers = 26 if name == 'router_residual' else 27
        value = native[name]
        require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                and value.dtype == torch.bfloat16 and value.shape == (count, layers, 2048),
                'Original full native BF16 trace changed: '+name)
    arrays = dict(a=native['a'][:, 1:].contiguous(),
        ffn=native['ffn'][:, :26].contiguous(),
        source_z1=native['router_residual'][:, 0].contiguous(),
        expert_ids=native['expert_ids'].contiguous())
    arrays.update({name: native[name].contiguous() for name in COORDINATES})
    validate_compact(arrays, count)
    rebuilt = reconstruct_residuals(arrays, lease=lease)
    require(_bits_equal(rebuilt, native['router_residual']),
            'CPU sequential BF16 reconstruction differs from the original full26 z')
    return arrays, dict(passed=True, native_BF16_two_additions=True,
        complete_residual_vectors=count*26, arithmetic_replay_vectors=count*25,
        source_z1_vectors=count, compared_bytes=rebuilt.numel()*rebuilt.element_size(),
        equality='all bytes, including BF16 rounding; no tolerance or FP32 reconstruction')


def encode_gzip(arrays):
    from safetensors.torch import save
    raw = save(arrays)
    require(len(raw) <= TEMP_LIMIT, 'Native packet exceeds32MiB temporary bound')
    stream = io.BytesIO()
    with gzip.GzipFile(filename='', fileobj=stream, mode='wb', compresslevel=6, mtime=0) as zipped:
        zipped.write(raw)
    payload = stream.getvalue()
    require(len(payload) <= TEMP_LIMIT, 'Compressed packet exceeds32MiB temporary bound')
    return payload, hashlib.sha256(raw).hexdigest(), len(raw)


def load_gzip(path, *, sha256=None, raw_sha256=None):
    from safetensors.torch import load
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= TEMP_LIMIT,
            'Unsafe or oversized compressed native packet')
    require(sha256 is None or sha_file(path) == sha256, 'Compressed native packet SHA changed')
    with gzip.open(path, 'rb') as stream:
        raw = stream.read(TEMP_LIMIT+1)
    require(len(raw) <= TEMP_LIMIT, 'Decompressed native packet exceeds32MiB')
    require(raw_sha256 is None or hashlib.sha256(raw).hexdigest() == raw_sha256,
            'Uncompressed native packet SHA changed')
    return load(raw)


def _safe(root, relative):
    root = Path(root).resolve()
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
            'Packet path must be relative')
    path = root/relative
    require(path.resolve().is_relative_to(root) and not path.is_symlink()
            and not any(p.is_symlink() for p in path.parents if p != root), 'Packet escaped collection root')
    return path


def _bytes_once(path, payload):
    """Never overwrite completed data, even if another writer races us."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())


def _json_once(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    require(len(payload) <= RECEIPT_LIMIT, 'Request/manifest metadata exceeds128KiB')
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        _bytes_once(temporary, payload)
        os.link(temporary, path)  # atomic publication, fails if destination exists
    finally:
        if temporary.exists(): temporary.unlink()


def checked_request(root, row, identity, *, kind):
    folder = Path(root)/kind/'requests'/trace_stem(row)
    receipt = folder/'complete.json'
    if not receipt.exists():
        return None
    require(not receipt.is_symlink(), 'Request receipt cannot be a symlink')
    value = read_json(receipt)
    require(value.get('passed') is True and value.get('schema') == SCHEMA
            and value.get('identity') == identity and value.get('id') == row['id']
            and value.get('kind') == kind and value.get('row_sha256') == digest(row)
            and value.get('input_ids') == row['input_ids'] and value.get('axes') == AXES,
            'Committed request identity changed')
    packet = value['compact']
    arrays = load_gzip(_safe(root, packet['path']), sha256=packet['sha256'], raw_sha256=packet['raw_sha256'])
    count = value['n_decode']; validate_compact(arrays, count)
    generated = value['generated_token_ids']
    require(len(generated) == count+1 and arrays['input_token_ids'].tolist() == generated[:-1]
            and arrays['next_token_ids'].tolist() == generated[1:]
            and arrays['absolute_positions'].tolist() == list(range(len(row['input_ids']), len(row['input_ids'])+count))
            and value.get('cpu_BF16_reconstruction', {}).get('passed') is True,
            'Committed generation/reconstruction proof changed')
    if kind == 'smoke':
        require(value.get('hook_generation_equal') is True and value.get('native_gate_replay_checks') == count*26
                and value.get('native_residual_checks') == count*54, 'Committed smoke audit changed')
        full = value['full_native']
        native = load_gzip(_safe(root, full['path']), sha256=full['sha256'], raw_sha256=full['raw_sha256'])
        rebuilt, _ = compact_native(native)
        require(set(rebuilt) == set(arrays) and all(_bits_equal(rebuilt[k], arrays[k]) for k in arrays),
                'Saved smoke full/compact packets differ')
    return value


def _completed_manifest(root, rows, identity, binding):
    """Revalidate every commit and the exact manifest inventory on reuse."""
    manifest = read_json(Path(root)/'complete.json')
    require(manifest.get('passed') is True and manifest.get('schema') == SCHEMA
            and manifest.get('identity') == identity and manifest.get('binding') == binding,
            'Completed collection identity changed')
    expected = []
    for row in rows:
        value = checked_request(root, row, identity, kind='evaluation')
        require(value is not None, 'Completed collection lost a request')
        path = Path(root)/'evaluation/requests'/trace_stem(row)/'complete.json'
        expected.append(dict(id=row['id'], category=row['category'], n_decode=value['n_decode'],
            metadata_path=str(path), metadata_sha256=sha_file(path)))
    require(manifest.get('requests') == expected and manifest.get('request_count') == len(rows)
            and manifest.get('n_decode_total') == sum(r['n_decode'] for r in expected),
            'Completed collection inventory/counts changed')
    for row in rows[:2]:
        smoke = checked_request(root, row, identity, kind='smoke')
        require(smoke is not None and smoke['n_decode'] > 0, 'Completed collection lost real decode smoke')
    return manifest


def commit_request(root, row, identity, kind, arrays, details, *, budget, lease=None, full_native=None):
    require(kind in ('smoke', 'evaluation'), 'Unknown capture namespace')
    require(checked_request(root, row, identity, kind=kind) is None, 'Request already committed')
    count = int(arrays['decode_steps'].numel()); validate_compact(arrays, count)
    attempt = Path(root)/kind/'requests'/trace_stem(row)/'attempts'/uuid.uuid4().hex
    packets = {}
    for name, tensor_map in [('compact', arrays)]+([('full_native', full_native)] if full_native is not None else []):
        check_lease(lease)
        payload, raw_sha, raw_bytes = encode_gzip(tensor_map)
        budget(len(payload)+RECEIPT_LIMIT)
        path = attempt/(name+'.safetensors.gz')
        _bytes_once(path, payload)
        packets[name] = dict(path=str(path.relative_to(root)), sha256=sha_file(path),
            raw_sha256=raw_sha, stored_bytes=len(payload), raw_bytes=raw_bytes)
    value = dict(details, passed=True, schema=SCHEMA, identity=identity, kind=kind,
        id=row['id'], category=row['category'], document_group=row['document_group'],
        row_sha256=digest(row), input_ids=row['input_ids'], n_decode=count, axes=AXES,
        **packets, written_at=now())
    check_lease(lease); budget(RECEIPT_LIMIT)
    _json_once(attempt.parent.parent/'complete.json', value)
    return checked_request(root, row, identity, kind=kind)


def _drain_owned(ctx, state, error):
    """Drain and retire ownership before the cache context attempts abort()."""
    for name in ('model_stream', 'copy_stream', 'prediction_stream'):
        try: getattr(ctx, name).synchronize()
        except BaseException as cleanup: error.add_note(name+' drain failed: '+repr(cleanup))
    if ctx.active:
        ctx.release()
    request = None if state is None else state.get('_request')
    if request is not None and not request.retired:
        try: request.abort()
        except BaseException as cleanup: error.add_note('Request abort failed; discard worker: '+repr(cleanup))


def _forward(ctx, layout, plan, cap, move, guard, row, maximum, *, capture, smoke, lease):
    import torch
    from .collector import generate_request
    from .history_live_b import PureDecodeObserver
    from .history_capture_v2 import HistoryObserver, assemble
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .rolling_live_trial import arbiter_policy
    require(not ctx.active and ctx.cpu_history is None and ctx.gpu_history is None,
            'Capture must remain demand-only with no predictor/history instance')
    require(ctx.tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False) == row['input_ids'],
            'Reviewed native input IDs changed')
    observer = None; state = None
    ctx.claim()
    started = time.perf_counter()
    try:
        ctx.sink.reset(row['id'])
        with arbiter_policy('fixed'), torch.inference_mode(), ExitStack() as stack:
            pure = PureDecodeObserver(ctx.model, lease)
            def early(layer):
                def hook(_module, _args):
                    if pure.phase == 'decode': ctx.sink.arbiter.close_early(pure.calls-2, layer)
                return hook
            for layer in range(2, 27):
                stack.callback(ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer), prepend=True).remove)
            stack.enter_context(pure)
            if capture:
                observer = stack.enter_context(HistoryObserver(ctx.model, ctx.spec, ctx.modules,
                    len(row['input_ids']), lease_path=lease, validate_residual=smoke, chunk_steps=16))
            dispatch = stack.enter_context(LruDispatchHooks(ctx.model, ctx.dispatch_proof, pure, 'Pure'))
            state = stack.enter_context(runtime.install_persistent_lru(ctx, layout, plan, cap, move, guard,
                mode='demand', request_id=row['id']))
            try:
                generated = generate_request(ctx.model, torch.tensor([row['input_ids']], dtype=torch.int64),
                    dict(seed=17, max_new_tokens=maximum, lease_path=lease), observer=observer)
                for stream in (ctx.model_stream, ctx.copy_stream, ctx.prediction_stream): stream.synchronize()
                ctx.release()
                ctx.sink.release(expected_predictions=0)
                require(pure.calls == len(generated) and len(generated) >= 1,
                        'Native prefill/decode/generation counts changed')
                audit = dispatch.summary()
                require(state.get('remaining_layers_cold') is True and state['gate_hook_count'] == 26
                        and audit['model_forwards_checked'] == len(generated), 'Demand LRU lifecycle audit incomplete')
            except BaseException as error:
                _drain_owned(ctx, state, error)
                raise
        result = dict(generated_token_ids=generated, model_forwards=len(generated),
            capture_wall_seconds=time.perf_counter()-started,
            timing_scope='Instrumented capture wall time; not unhooked inference latency',
            native_dispatch_forwards=audit['model_forwards_checked'],
            demand_only=True, predictions_submitted=0, cold_nonresident_layers=True,
            persistent_slots=560, active_request_retired=True)
        if observer is not None:
            native = assemble(observer, ctx.spec, generated, len(row['input_ids']))
            count = len(generated)-1
            require(observer.route_checks == count*26, 'Native Gate/expert argument check coverage incomplete')
            result.update(cache_kind=observer.cache_kind, cache_checks=observer.cache_checks,
                native_route_argument_checks=observer.route_checks,
                native_residual_checks=observer.residual_checks)
            if smoke:
                from .wildchat_collect import _native_smoke_checks
                checks, gates = _native_smoke_checks(native, observer, ctx.model, ctx.spec, ctx.modules, lease=lease)
                result.update(native_residual_trace_replay_checks=checks, native_gate_replay_checks=gates)
            observer.cache_object = None
            return generated, native, result
        return generated, None, result
    except BaseException as error:
        _drain_owned(ctx, state, error)
        raise
    finally:
        if ctx.active: ctx.release()


def collect(lease, experiment):
    """Actual CUDA entry; root must launch this through its shared admission guard."""
    require(bool(lease), 'An admitted business lease is required')
    check_lease(lease)
    rows, inputs = load_evaluation(experiment)
    cfg = experiment.config(); root = Path(experiment.ROOT)/'collection'
    binding = dict(schema=SCHEMA, config_identity=cfg['identity'], inputs=inputs,
        source_sha256=_source_hashes(), axes=AXES, seed=17, max_new_tokens=65,
        model_path=str(Path(experiment.MODEL).resolve()), model_repo='deepseek-ai/DeepSeek-V2-Lite',
        model_revision=cfg.get('revision', getattr(experiment, 'REVISION', None)),
        max_decode=64, dtype='bfloat16', GPU_sample_target=24_000_000_000,
        allocator_limit=22_000_000_000, capture_mode='demand', native_top_k=6,
        history_used_for_prediction=False, online_fine_during_capture=False)
    identity = digest(binding)
    manifest_path = root/'complete.json'
    if manifest_path.exists():
        return _completed_manifest(root, rows, identity, binding)
    experiment.budget(TEMP_LIMIT)
    import torch
    from . import prefetch_p75_cache as capacity
    from . import cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .cpu_background_model import build
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .collector import json_native_info
    require(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1,
            'Fixed runtime and one CPU Torch thread required')
    require(torch.cuda.is_available(), 'Actual CUDA checkpoint required')
    ctx = None; guard = None; memory = None; primary_error = None
    with capacity.memory_target(), capacity.installed(3) as layout_binding, execution('demand', torch):
        try:
            guard = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
                interval=.5, stale_after=3., fault_path=Path(experiment.EX)/'capture_memory_fault.json').start()
            job = dict(mode='demand', model_path=str(experiment.MODEL), lease_path=lease)
            ctx, layout, plan, cap, move, legacy_records, legacy_prepared, setup = build(job, guard)
            require(ctx.cpu_history is None and ctx.gpu_history is None
                    and ctx.arena is None and ctx.expert_slot_engine.slot_count == 560,
                    'Capture unexpectedly allocated prediction state or wrong cache')
            # These historical artifacts are required by the frozen builder's
            # identity checks; no fresh request is added or looked up there.
            setup.update(legacy50_raw_inputs_loaded_but_unused_for_prediction=True,
                legacy50_prediction_history_used=False,
                requested_prediction_history='not loaded by this capture worker; CPU replay owns coarse/fine',
                legacy_record_count=len(legacy_records), axes=AXES, layout_binding=layout_binding,
                capture_identity=identity)
            del legacy_records, legacy_prepared
            setup_path = root/'setup.json'
            if not setup_path.exists():
                experiment.budget(1 << 20); _json_once(setup_path, json_native_info(setup))
            else:
                require(read_json(setup_path).get('capture_identity') == identity, 'Prior capture setup identity changed')
            for kind, selected, maximum in (('smoke', rows[:2], 9), ('evaluation', rows, 65)):
                for row in selected:
                    check_lease(lease); guard(); experiment.budget(TEMP_LIMIT)
                    if checked_request(root, row, identity, kind=kind) is not None: continue
                    baseline = None
                    if kind == 'smoke':
                        baseline, _, _ = _forward(ctx, layout, plan, cap, move, guard, row, maximum,
                            capture=False, smoke=False, lease=lease)
                    generated, native, details = _forward(ctx, layout, plan, cap, move, guard, row, maximum,
                        capture=True, smoke=kind == 'smoke', lease=lease)
                    if baseline is not None:
                        require(generated == baseline, 'Capture hooks changed native greedy generated Tokens')
                    compact, proof = compact_native(native, lease=lease)
                    eos = ctx.model.generation_config.eos_token_id
                    eos_set = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
                    details.update(hook_generation_equal=(generated == baseline) if baseline is not None else None,
                        cpu_BF16_reconstruction=proof, actual_cuda=True,
                        stop_reason='eos' if generated[-1] in eos_set else 'max_new_tokens',
                        source=row.get('source'), max_new_tokens=maximum)
                    require(not any(x in eos_set for x in generated[:-1]), 'EOS was forwarded')
                    commit_request(root, row, identity, kind, compact, details,
                        budget=experiment.budget, lease=lease,
                        full_native=native if kind == 'smoke' else None)
                    del compact, native
                    print(json.dumps(dict(phase='wildchat_oneahead_request_committed', kind=kind,
                        id=row['id'], n_decode=len(generated)-1)), flush=True)
                if kind == 'smoke':
                    smoke = [checked_request(root, row, identity, kind=kind) for row in selected]
                    require(all(r['n_decode'] > 0 for r in smoke), 'Both smoke inputs must exercise real decode')
            for stream in (ctx.model_stream, ctx.copy_stream, ctx.prediction_stream): stream.synchronize()
            runtime.close_persistent_slots(ctx)
            ctx = None
            gc.collect(); torch.cuda.empty_cache()
            memory = guard.stop(); guard = None
        except BaseException as error:
            primary_error = error
            raise
        finally:
            cleanup_errors = []
            if ctx is not None:
                try:
                    for stream in (ctx.model_stream, ctx.copy_stream, ctx.prediction_stream): stream.synchronize()
                    if ctx.active: ctx.release()
                    runtime.close_persistent_slots(ctx)
                except BaseException as error:
                    cleanup_errors.append(error)
                ctx = None
                gc.collect(); torch.cuda.empty_cache()
            if guard is not None:
                try: guard.stop()
                except BaseException as error: cleanup_errors.append(error)
            if cleanup_errors:
                if primary_error is not None:
                    for error in cleanup_errors: primary_error.add_note('Capture cleanup failed; discard worker: '+repr(error))
                else:
                    for error in cleanup_errors[1:]: cleanup_errors[0].add_note('Additional cleanup failure: '+repr(error))
                    raise cleanup_errors[0]
    require(experiment.config()['identity'] == cfg['identity'] and _source_hashes() == binding['source_sha256']
            and sha_file(inputs['path']) == inputs['sha256']
            and sha_file(inputs['review_path']) == inputs['review_sha256'],
            'Frozen configuration/source/input changed during capture')
    requests = []
    for row in rows:
        value = checked_request(root, row, identity, kind='evaluation')
        require(value is not None, 'Evaluation collection incomplete')
        path = root/'evaluation/requests'/trace_stem(row)/'complete.json'
        requests.append(dict(id=row['id'], category=row['category'], n_decode=value['n_decode'],
            metadata_path=str(path), metadata_sha256=sha_file(path)))
    result = dict(passed=True, schema=SCHEMA, identity=identity, binding=binding,
        request_count=len(requests), n_decode_total=sum(r['n_decode'] for r in requests),
        smoke_request_count=2, requests=requests, memory=memory, actual_cuda=True,
        prediction_or_performance_results=False, written_at=now())
    check_lease(lease); experiment.budget(RECEIPT_LIMIT)
    _json_once(manifest_path, result)
    return result
