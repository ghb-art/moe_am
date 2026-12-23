"""Original GSM8K, four-arm cache-reuse ablation worker.

Only called inside the separately guarded experiment container.  No launcher,
platform-service control or monitor is owned here.  The original one-layer
CPU predictor and full50-request history are reused, never a coarse/fine bank.
"""
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .cache_ablation_live import ARMS, arm_properties

ROOT = Path('/opt/moe/data/results/deepseek_cache_reuse_ablation_v1')


def plan(request_ids, stage, *, seed=17):
    """Frozen request order, balanced cyclic arm positions over three rounds."""
    if len(request_ids) != 5 or len(set(request_ids)) != 5:
        raise ValueError('The original five distinct timing requests are required')
    if stage == 'smoke':
        return [(0, rid, arm) for rid in request_ids[:2] for arm in ARMS]
    if stage != 'pilot':
        raise ValueError('Only smoke and the bounded formal pilot are supported')
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    return [(round_index, rid, arm)
        for round_index in range(3) for position, rid in enumerate(request_ids)
        for arm in order[(position+round_index)%4:]+order[:(position+round_index)%4]]


def cgroup_snapshot():
    """Charged resources, outside the actual request timing boundary."""
    result = {}
    for name in ('memory.current', 'memory.peak', 'memory.max', 'memory.events',
                 'cpu.max', 'cpu.stat', 'cpuset.cpus.effective'):
        try:
            result[name] = (Path('/sys/fs/cgroup')/name).read_text().strip()
        except OSError as error:
            result[name] = {'unmeasured': str(error)}
    return result


def request_key(request_id):
    return hashlib.sha256(request_id.encode()).hexdigest()[:24]


def load_reference(item):
    path = Path(item['reference_path'])
    if path.is_symlink() or sha_file(path) != item['reference_sha256']:
        raise ValueError('Exported original CPU prediction reference changed')
    result = {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = int(row['decode_step']), int(row['target_layer'])
            if key in result:
                raise ValueError('Repeated original prediction reference coordinate')
            result[key] = row
    if set(result) != {(t, layer) for t in range(64) for layer in range(2, 27)}:
        raise ValueError('Original CPU reference must contain all1600 predictions')
    return result


def _save(directory, result, job):
    directory.mkdir(parents=True, exist_ok=True)
    details = {key: result.pop(key) for key in
               ('transfers', 'demand_events', 'gate_events', 'prediction_events')}
    path = directory/'events.json.gz'
    temporary = directory/'.events.partial'
    with temporary.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as stream:
        stream.write(json.dumps(details, ensure_ascii=False, separators=(',', ':'),
                                allow_nan=False).encode())
    temporary.replace(path)
    atomic_json(directory/'trial.json', result)
    proof = dict(passed=True, identity=job['identity'], arm=result['arm'],
        request_id=result['request_id'], round=result['round'],
        trial_sha256=sha_file(directory/'trial.json'), events_sha256=sha_file(path), at=now())
    atomic_json(directory/'complete.json', proof)
    return proof


def _completed(directory, job, rid, arm, round_index):
    path = directory/'complete.json'
    if not path.exists():
        return None
    proof = read_json(path)
    if (proof.get('passed') is not True or proof.get('identity') != job['identity']
            or proof.get('request_id') != rid or proof.get('arm') != arm
            or proof.get('round') != round_index
            or sha_file(directory/'trial.json') != proof.get('trial_sha256')
            or sha_file(directory/'events.json.gz') != proof.get('events_sha256')):
        raise ValueError('Previously committed ablation trial changed')
    return proof


def _apply_precision(torch):
    from .noextra_precision import settings
    saved = read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')['settings']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved['bf16_reduced_precision_reduction']
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = saved['fp16_reduced_precision_reduction']
    if settings() != saved:
        raise RuntimeError('Original frozen precision switches differ')


def run(job, guard):
    """One shared-model stage; resume only fully committed requests."""
    import torch
    from .cache_ablation_live import run_request
    from .cache_ablation_policy import installed as policy_scope
    from .cpu_background_model import build
    from .cpu_shared_completion import installed as shared_scope
    from .cpu_executor_system import native_counter_capture, checked_native_counts, NATIVE_STATS
    from .five_core_evaluation import load_request_record
    from .five_core_live import _rss
    from .gamma_async_report import REQUEST_IDS
    from .layer_ahead_13g import execution
    from .layer_lru_13g_cache import layout_metadata
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots, slot_audit

    stage = job['stage']
    inputs = read_json(ROOT/'inputs.json')
    ids = inputs['request_ids']
    if tuple(ids) != tuple(REQUEST_IDS):
        raise ValueError('This ablation must use the original five fixed GSM8K requests')
    items = {item['id']: item for item in inputs['requests']}
    if set(items) != set(ids):
        raise ValueError('Ablation input inventory is incomplete')
    trials = plan(ids, stage)
    _apply_precision(torch)
    ctx = None
    error = None
    started = time.perf_counter()
    base = ROOT/'gpu'/stage
    base.mkdir(parents=True, exist_ok=True)
    receipts, warmups = [], []
    try:
        # Build the original full CPU history once. Demand arms intentionally
        # retain the same common resources; they are not minimum-RAM baselines.
        with execution('l1', torch), shared_scope():
            ctx, layout, memory_plan, cap, move, records, prepared, setup = build(
                {**job, 'mode': 'background'}, guard)
        if len(records) != 50:
            raise ValueError('Original full50-request history was not retained')
        references = {}
        for rid in ids:
            item = items[rid]
            _source, metadata = prepared[rid]
            if (metadata['input_ids'] != item['input_ids']
                    or metadata['generated_token_ids'] != item['generated_token_ids']
                    or metadata['stop_reason'] != item['stop_reason']
                    or sha_file(item['metadata_path']) != item['metadata_sha256']
                    or sha_file(item['trace_path']) != item['trace_sha256']):
                raise ValueError('Original request/trace identity differs from the frozen manifest')
            references[rid] = load_reference(item)
        physical = slot_audit(ctx)
        setup.update(inputs_sha256=sha_file(ROOT/'inputs.json'),
            actual_history_requests=len(records), physical_layer_cache=layout_metadata(ctx, 'layer'),
            common_prediction_resources_retained_in_demand=True,
            prediction_history='Original50 full trajectories, leave-request/group-out plus causal online history',
            GPU_sample_target_bytes=13_000_000_000, initial_slot_audit=physical,
            cgroup_before=cgroup_snapshot(), cpu_memory_before=_rss(),
            expected_trials=len(trials), arms=list(ARMS), uniform_transfer_completion_events=2)
        atomic_json(base/'setup.json', setup)

        def one(rid, arm, round_index, maximum, audit):
            check_lease(job['lease_path'])
            guard()
            record, metadata = prepared[rid]
            record = load_request_record(record)  # original27-layer a/ffn layout
            prop = arm_properties(arm)
            reference = references[rid] if prop['prefetch'] else None
            with ExitStack() as stack:
                native = stack.enter_context(native_counter_capture())
                stack.enter_context(execution('l1' if prop['prefetch'] else 'demand', torch))
                # Demand execution already shares this Event; the same scope
                # is installed uniformly so background uses exactly two too.
                stack.enter_context(shared_scope())
                stack.enter_context(policy_scope(no_reuse=prop['no_reuse']))
                before = dict(native[0]) if native else None
                charged_before = cgroup_snapshot()
                torch.cuda.reset_peak_memory_stats()
                result = run_request(ctx, layout, memory_plan, cap, move, guard, record, metadata,
                    arm=arm, maximum=maximum, reference=reference, audit=audit)
                if not native or before is None:
                    raise RuntimeError('Common native expert execution counters are absent')
                counts = {name: native[0][name]-before[name] for name in NATIVE_STATS}
                result['native_expert_stats'] = checked_native_counts(
                    'specialized' if prop['prefetch'] else 'demand_native', result['decode_steps'], counts)
                result.update(round=round_index, cpu_memory=_rss(), cgroup_before=charged_before,
                    cgroup_after=cgroup_snapshot(), cache_layout=layout_metadata(ctx, 'layer'),
                    sampled_gpu_peak_bytes=guard.max_device_used_bytes,
                    gpu_sample_scope='Cumulative finite device sampling in this worker; not an instantaneous hard cap',
                    prediction_reference_sha256=items[rid]['reference_sha256'] if prop['prefetch'] else None,
                    prediction_state_bitwise_audit_events=(25*result['decode_steps'] if audit and prop['prefetch'] else 0),
                    common_prediction_resources_retained_in_demand=True)
            guard()
            if slot_audit(ctx)['storage_signature'] != physical['storage_signature']:
                raise RuntimeError('Physical256-slot arena changed between requests')
            expected_steps = 8 if maximum == 9 else 64
            if result['decode_steps'] != expected_steps:
                raise ValueError('Original fixed request decode length changed')
            return result

        if stage == 'pilot':
            for arm in ARMS:
                warm_start = time.perf_counter()
                result = one(ids[0], arm, -1, 9, False)
                warmups.append(dict(arm=arm, decode_steps=result['decode_steps'],
                    wall_s=time.perf_counter()-warm_start, request_ms=result['request_ms']))
        for round_index, rid, arm in trials:
            directory = base/('round'+str(round_index))/arm/request_key(rid)
            proof = _completed(directory, job, rid, arm, round_index)
            if proof is None:
                result = one(rid, arm, round_index, 9 if stage == 'smoke' else 65, stage == 'smoke')
                proof = _save(directory, result, job)
            receipts.append(dict(path=str(directory/'complete.json'), sha256=sha_file(directory/'complete.json'), **proof))
            print(json.dumps(dict(stage=stage, completed=len(receipts), total=len(trials),
                                  round=round_index, arm=arm, request_id=rid)), flush=True)
        torch.cuda.synchronize()
        close_persistent_slots(ctx)
        guard()
        result = dict(passed=True, identity=job['identity'], stage=stage, trials=len(receipts),
            trial_receipts=receipts, warmups=warmups, resources_closed=True,
            setup_sha256=sha_file(base/'setup.json'), inputs_sha256=sha_file(ROOT/'inputs.json'),
            cgroup_after=cgroup_snapshot(), cpu_memory_after=_rss(),
            wall_s=time.perf_counter()-started, at=now(),
            resource_close_scope='Prediction/transfer queues drained, logical requests retired and physical expert arena closed; model process exits next')
        atomic_json(base/'complete.json', result)
        return result
    except BaseException as exc:
        error = exc
        raise
    finally:
        if ctx is not None and not ctx.expert_slot_engine.closed:
            try:
                torch.cuda.synchronize()
                close_persistent_slots(ctx)
            except BaseException as extra:
                if error is None:
                    raise
                error.add_note('Cache ablation cleanup: '+repr(extra))
