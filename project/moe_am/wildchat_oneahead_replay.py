"""CPU D1/Top6 replay: a fixed WildChat BF16 bank, with optional FIFO64.

Both arms use the same existing query, exact-match and gamma-only route.
Fine records are published only after all predictions of a complete Token;
FIFO state survives request boundaries and starts empty at each stream reset.
Import does not load Torch, a model, native code or an experiment controller.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import math
import statistics
import time

from .common import check_lease, read_json, sha_file

TARGETS = tuple(range(2, 27))
SCOPES = ('main', 'first_decode')
METHOD = 'fixed_coarse_cpu_oneahead_top6'
MODEL_REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
ARMS = ('coarse_only', 'coarse_fifo64')
COARSE_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
SELECTION = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1/selection.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


class StreamHistory:
    """Borrow one coarse bank; own one bounded, causally growing stream state."""
    layers, lead = TARGETS, 1

    def __init__(self, arrays, coordinates, context, *, arm='coarse_only', lease=None):
        from .fifo_capacity_core import _bank_arrays
        require(arm in ARMS, 'Only fixed coarse and its frozen FIFO64 extension are allowed')
        self.arrays, self.coordinates, self.context = _bank_arrays(arrays), tuple(coordinates), context
        require(len(self.coordinates) == 1024, 'Retain all1024 fixed BF16 coarse records')
        self.arm, self.lease = arm, lease
        self.coarse_ids = frozenset(str(c['request_id']) for c in coordinates)
        self._request = None
        self.reset_stream()

    def reset_stream(self):
        from .fine_sim_lru_state import FineState
        require(self._request is None or self._request.closed, 'Cannot reset an unfinished request')
        self._request = None
        self.state = FineState(self.arrays, self.coordinates,
            mode='coarse_only' if self.arm == 'coarse_only' else 'coarse_recent', capacity=64)
        self.completed_requests, self.completed_groups = {}, {}

    def for_request(self, record, *, audit=False):
        from .fifo_capacity_core import CpuFineRequest, _predictor
        check_lease(self.lease)
        require(self._request is None or self._request.closed, 'Previous request has not retired')
        require(record['id'] not in self.completed_requests, 'Repeated request requires an explicit stream reset')
        require(record['id'] not in self.coarse_ids, 'Evaluation request is already in the coarse bank')
        self._request = CpuFineRequest(self.state, _predictor(self.state, self.context), record,
            guard=lambda: check_lease(self.lease), max_steps=64, audit=audit)
        return self._request

    def retire_request(self, record, count):
        require(self._request is not None and self._request.closed, 'Close the request before recording retirement')
        self.completed_requests[record['id']] = count
        self.completed_groups[record['id']] = record['document_group']


def prepare_history(model_path, lease=None, *, arm='coarse_only', shared=None):
    """Load the sealed BF161024 bank once; another arm may borrow its storage."""
    import torch
    from .coarse_replay import context
    from .fine_sim_lru_data import verify_coarse
    from .fine_sim_lru_replay import load_fixed_bank
    from .prefetch_residual_native import load as residual_load, DEFAULT_BUILD as RESIDUAL_BUILD
    require(arm in ARMS, 'Unknown history arm')
    require(torch.__version__ == '2.11.0+cu130' and torch.get_num_threads() == 1
            and not torch.cuda.is_initialized(), 'Use the fixed one-thread CPU-only worker')
    check_lease(lease); begin = time.perf_counter_ns()
    selection = read_json(SELECTION)
    require(selection.get('passed') is True and selection.get('chosen_capacity') == 64
            and selection.get('test_labels_used_for_choice') is False,
            'Reuse the earlier validation-selectedFIFO64 without retuning')
    if shared is None:
        provenance = verify_coarse(COARSE_ROOT, '/opt/moe/data/execution/deepseek_wildchat_coarse_v1')
        arrays, coordinates, payload_sha = load_fixed_bank(COARSE_ROOT/'bank_1024')
        ctx, residual_module = context(model_path), residual_load()
    else:
        require(isinstance(shared, StreamHistory), 'Shared history must be this original fixed-bank adapter')
        arrays, coordinates, ctx = shared.arrays, shared.coordinates, shared.context
        provenance, payload_sha = shared.provenance, shared.payload_sha
        residual_module = shared._wildchat_residual_module
    loaded = time.perf_counter_ns()
    history = StreamHistory(arrays, coordinates, ctx, arm=arm, lease=lease)
    history.provenance, history.payload_sha = provenance, payload_sha
    history._wildchat_residual_module = residual_module
    done = time.perf_counter_ns()
    setup = dict(passed=True, model_revision=MODEL_REVISION, arm=arm, coarse_records=1024,
        coarse_origin_requests=800, coarse_payload_sha256=payload_sha, coarse_provenance=provenance,
        fifo_capacity=64 if arm == 'coarse_fifo64' else 0, fifo_initial_records=0,
        fifo_selection_sha256=sha_file(SELECTION), history_layers=list(TARGETS),
        residual_build_sha256=sha_file(RESIDUAL_BUILD/'build.json'),
        native_module=ctx[1].__name__, residual_module=residual_module.__name__,
        history_and_context_loading_ms=(loaded-begin)/1e6,
        index_preparation_ms=(done-loaded)/1e6, total_setup_ms=(done-begin)/1e6,
        external_evaluation_not_registered_as_offline_history=True,
        coarse_storage_shared=shared is not None, cuda_initialized=torch.cuda.is_initialized(),
        scope='Fixed BF16 coarse; optional boundedFIFO64 grows only from completed real evaluation Tokens')
    require(setup['cuda_initialized'] is False, 'CPU history preparation initialized CUDA')
    return history, setup


def validate_arrays(arrays):
    """No invented layer0 attention: axes are explicit physical ranges."""
    import torch
    required = ('a', 'ffn', 'source_z1', 'expert_ids')
    require(all(name in arrays for name in required), 'Incomplete native WildChat trace')
    a = arrays['a']
    require(isinstance(a, torch.Tensor) and a.ndim == 3, 'Expected native attention[D,26,2048]')
    count = int(a.shape[0])
    require(0 <= count <= 64, 'At most64 actual single-Token decode forwards')
    expected = dict(a=((count,26,2048),torch.bfloat16),
                    ffn=((count,26,2048),torch.bfloat16),
                    source_z1=((count,2048),torch.bfloat16),
                    expert_ids=((count,26,6),torch.int64))
    for name, (shape, dtype) in expected.items():
        value = arrays[name]
        require(isinstance(value,torch.Tensor) and value.device.type == 'cpu'
                and value.dtype == dtype and tuple(value.shape) == shape
                and value.is_contiguous() and not value.is_neg() and not value.is_conj(),
                'Unexpected native trace dtype/device/physical axis: '+name)
    for name in ('input_token_ids', 'absolute_positions', 'decode_steps', 'next_token_ids'):
        if name in arrays:
            value = arrays[name]
            require(isinstance(value,torch.Tensor) and value.device.type == 'cpu'
                    and value.dtype == torch.int64 and tuple(value.shape) == (count,),
                    'Invalid real decode coordinates: '+name)
    if 'decode_steps' in arrays:
        require(arrays['decode_steps'].tolist() == list(range(count)), 'Decode steps are not consecutive')
    if 'next_token_ids' in arrays and 'input_token_ids' in arrays:
        require(arrays['next_token_ids'][:-1].tolist() == arrays['input_token_ids'][1:].tolist(),
                'Generated/consumed decode Token correspondence differs')
    return count


def load_request(row, collection_root):
    """Verify the submitted metadata, compressed packet and native raw bytes."""
    from .wildchat_oneahead_collect import load_gzip, SCHEMA, AXES
    root = Path(collection_root).resolve()
    metadata_path = Path(row['metadata_path'])
    original = root/metadata_path if not metadata_path.is_absolute() else metadata_path
    path = original.resolve()
    require(not original.is_symlink() and path.is_relative_to(root) and sha_file(path) == row['metadata_sha256'],
            'Request metadata is outside collection or its identity changed')
    metadata = read_json(path)
    require(metadata.get('passed') is True and metadata.get('schema') == SCHEMA
            and metadata.get('kind') == 'evaluation' and metadata.get('axes') == AXES
            and metadata.get('id') == row['id'] and metadata.get('n_decode') == row['n_decode'],
            'Submitted native request identity/schema changed')
    for name in ('document_group','category','input_ids','row_sha256','identity'):
        if name in row:
            require(metadata.get(name) == row[name], 'Request source metadata differs: '+name)
    compact = metadata['compact']; raw_path=root/compact['path']; packet=raw_path.resolve()
    require(not raw_path.is_symlink() and packet.is_relative_to(root), 'Compressed native packet escapes collection')
    arrays = load_gzip(packet,sha256=compact['sha256'],raw_sha256=compact['raw_sha256'])
    count = validate_arrays(arrays)
    require(count == int(row['n_decode']), 'Actual compact decode count differs from manifest')
    return arrays


def _row(row):
    require(isinstance(row,dict) and all(isinstance(row.get(k),str) and row[k]
            for k in ('id','document_group','category')), 'Evaluation requires id/group/category')
    return {k: row[k] for k in ('id', 'document_group', 'category')}


@contextmanager
def _scope(history):
    import torch
    from .prefetch_residual_native import installed
    require(not torch.cuda.is_initialized() and torch.get_num_threads() == 1,
            'One-thread CPU replay must not use CUDA')
    native = getattr(history, '_wildchat_residual_module', None)
    require(native is not None, 'Prepare the validated real-residual module once before replay')
    with torch.inference_mode(), installed(module=native):
        yield


def _residual():
    from .cpu_incremental_actor import RealResidual
    return RealResidual()


def _state_sha(value):
    import torch
    bits = value.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(bits).hexdigest()


def _ids(value):
    values = value.tolist() if hasattr(value, 'tolist') else value
    require(isinstance(values,(list,tuple)) and len(values) == len(set(values)) == 6
            and all(type(i) is int and 0 <= i < 64 for i in values), 'Expected six CPU-readable expert IDs')
    return list(values)


def _candidate(history, row, step, candidate, reason):
    if candidate is None:
        require(reason is not None, 'Missing candidate needs an explicit fallback reason')
        return
    rid, u = candidate['request_id'], candidate['decode_step']
    require(type(u) is int and u >= 1, 'Historical decode0 is not an eligible endpoint')
    require(isinstance(candidate.get('document_group'),str) and candidate['document_group'],
            'Selected history lacks its isolation group')
    if rid == row['id']:
        require(history.arm == 'coarse_fifo64' and u < step, 'Online history read a current or future Token')
    else:
        require(candidate.get('document_group') != row['document_group'], 'Same-source group entered prediction')
        if rid not in history.coarse_ids:
            require(history.arm == 'coarse_fifo64' and rid in history.completed_requests
                    and u < history.completed_requests[rid], 'A future or uncompleted request enteredFIFO')


def _episode(history, row, arrays, count, *, measure=False, observe=None, lease=None):
    """One causal request. Truth/formatting callbacks are absent from timing."""
    descriptor = _row(row); check_lease(lease)
    started = time.perf_counter_ns()
    request = history.for_request(descriptor, audit=False)
    residual = _residual(); prepared = time.perf_counter_ns()
    events, tokens, updates = [], [], []
    for step in range(count):
        check_lease(lease); token_started = time.perf_counter_ns()
        request.begin_token(step); residual.begin_token(step)
        for target in TARGETS:
            event_started = time.perf_counter_ns() if measure else None
            # a axis=physical1..26; ffn axis=physical0..25.
            m = arrays['ffn'][step,target-2]
            a = arrays['a'][step,target-2]
            z = residual.accept(target,m,a,arrays['source_z1'][step] if target == 2 else None)
            request.reveal('m',target-2,m); request.reveal('a',target-1,a)
            value = request.first(target,z)
            ready = time.perf_counter_ns() if measure else None
            if measure:
                events.append((step,target,ready-event_started,value['raw_candidates'],value['valid_candidates']))
            elif observe is not None:
                observe(step,target,z,value)
        request.reveal('m',25,arrays['ffn'][step,25])
        request.reveal('a',26,arrays['a'][step,25])
        update = request.finish_token(); residual.finish_token()
        updates.append(update)
        if measure:
            tokens.append((step,time.perf_counter_ns()-token_started))
    loop_done = time.perf_counter_ns()
    # A failed/incomplete request must propagate to the worker; never silently
    # reuse a native request with an unknown publication/retirement state.
    request.end_request(); history.retire_request(descriptor,count); ended = time.perf_counter_ns()
    return dict(events=events,tokens=tokens,updates=updates,request_setup_ns=prepared-started,
        predictor_loop_ns=loop_done-prepared,request_retire_ns=ended-loop_done,
        request_wall_ns=ended-started,decode_steps=count)


def request_statistics(events, row):
    """Retain empty layers/scopes as missing, never as zero accuracy."""
    by_layer, summary = [], []
    for scope in SCOPES:
        own = [e for e in events if (e['decode_step'] == 0) == (scope == 'first_decode')]
        for layer in TARGETS:
            part = [e for e in own if e['target_layer'] == layer]
            by_layer.append(dict(request_id=row['id'],category=row['category'],scope=scope,
                target_layer=layer,n_events=len(part),
                recall_at_6=statistics.mean(e['recall_at_6'] for e in part) if part else None,
                exact_match=statistics.mean(e['exact_match'] for e in part) if part else None,
                fallback_rate=statistics.mean(e['fallback_reason'] is not None for e in part) if part else None))
        layers = [e for e in by_layer if e['scope'] == scope and e['n_events']]
        summary.append(dict(request_id=row['id'],category=row['category'],scope=scope,
            n_events=len(own),valid_layers=len(layers),
            recall_at_6=statistics.mean(e['recall_at_6'] for e in layers) if layers else None,
            exact_match=statistics.mean(e['exact_match'] for e in layers) if layers else None,
            fallback_rate=statistics.mean(e['fallback_rate'] for e in layers) if layers else None))
    return by_layer, summary


def replay(history, row, arrays, *, audit=True, log=None, lease=None):
    """Accuracy replay; all labels are read only after this event is sealed."""
    require(type(audit) is bool, 'Explicit audit flag required')
    count = validate_arrays(arrays); _row(row); events = []
    require(tuple(history.layers) == TARGETS and history.lead == 1,
            'Only current one-layer Top6 target2..26 history is allowed')
    require(row['id'] not in history.coarse_ids, 'Held-out WildChat input leaked into offline history')
    def observe(step,target,z,value):
        ids = _ids(value['ids']); truth = _ids(arrays['expert_ids'][step,target-1])
        _candidate(history,row,step,value['candidate'],value['fallback_reason'])
        overlap = len(set(ids) & set(truth))
        event = dict(request_id=row['id'],dataset='wildchat',category=row['category'],
            decode_step=step,target_layer=target,source_layer=target-1,method=METHOD,
            stage='first',scope='first_decode' if step == 0 else 'main',
            predicted_experts=ids,native_selected_experts=truth,recall_at_6=overlap/6,
            exact_match=int(overlap == 6),candidate=value['candidate'],
            fallback_reason=value['fallback_reason'],score=value.get('score'),
            raw_candidates=value['raw_candidates'],valid_candidates=value['valid_candidates'])
        event.update(arm=history.arm,candidate_source=value.get('source'),
                     candidate_publish_seq=value.get('publish_seq'),
                     candidate_generation=value.get('candidate_generation'),
                     legal_publish_cutoff=history.state.sequence)
        if value.get('source') == 'fine':
            require(value['publish_seq'] <= history.state.sequence, 'Unpublished fine record selected')
        if audit:
            event.update(predicted_state_sha256=_state_sha(value['state']),
                         real_source_state_sha256=_state_sha(z))
        for name in ('input_token_ids','absolute_positions'):
            if name in arrays:
                event['input_token_id' if name == 'input_token_ids' else 'absolute_position'] = int(arrays[name][step])
        events.append(event)
        if log is not None:
            log(event)
    with _scope(history):
        lifecycle = _episode(history,row,arrays,count,observe=observe,lease=lease)
    require(len(events) == count*25, 'Held-out prediction coverage is incomplete')
    by_layer, quality = request_statistics(events,row)
    return dict(passed=True,request_id=row['id'],category=row['category'],method=METHOD,
        arm=history.arm,decode_steps=count,events=events,by_layer=by_layer,quality=quality,
        status='complete' if count else 'no_decode_events',lifecycle=lifecycle,
        scope='Accuracy/audit replay; its wall time includes checks and must not be used as predictor latency')


def audit_coarse_reference(history, row, arrays, *, max_steps=2, layers=(2,12,25,26), lease=None):
    """Small separate audit against the original BF16 native and NumPy paths.

    This never supplies reference values/IDs to the live predictor. It requires
    the coarse-only arm so the original fixed-bank reference has the identical
    history, and may report numerical differences rather than conceal them.
    """
    import numpy as np
    import torch
    from .wildchat_bank import FixedBF16Request, reference_prediction
    require(history.arm == 'coarse_only', 'The old fixed-bank reference has no onlineFIFO')
    require(type(max_steps) is int and max_steps > 0 and set(layers).issubset(TARGETS),
            'Invalid small reference audit range')
    count=min(validate_arrays(arrays),max_steps); history.reset_stream()
    tensors = {name: torch.from_numpy(value) for name,value in history.arrays.items()}
    for name in ('values_a','values_m'):
        tensors[name]=tensors[name].view(torch.bfloat16)
    reference=FixedBF16Request(tensors,history.coordinates,*history.context,row['id'],row['document_group'])
    checks=[]
    def observe(step,target,z,value):
        if target not in layers:
            return
        qa,qm=arrays['a'][step,target-2],arrays['ffn'][step,target-2]
        native=reference.predict(target,z,qa,qm)
        coordinate,state,ids=reference_prediction(reference,target,z,qa,qm)
        def key(c):return None if c is None else (c['request_id'],c['decode_step'])
        native_ok=(key(native['candidate']) == key(value['candidate'])
            and native['fallback_reason'] == value['fallback_reason']
            and native['ids'] == value['ids'] and torch.equal(native['state'].view(torch.uint16),value['state'].view(torch.uint16)))
        independent_ok=(key(coordinate) == key(value['candidate']) and ids == value['ids']
            and torch.equal(state.view(torch.uint16),value['state'].view(torch.uint16)))
        q1,q2=native['query_keys'].numpy(),value['query_keys'].numpy()
        checks.append(dict(decode_step=step,target_layer=target,original_native_equal=native_ok,
            independent_numpy_equal=independent_ok,query_keys_bitwise_equal=np.array_equal(q1.view(np.uint32),q2.view(np.uint32)),
            query_key_max_absolute_difference=float(np.max(np.abs(q1-q2))),
            actual_candidate=key(value['candidate']),reference_candidate=key(coordinate)))
    with _scope(history):
        _episode(history,row,arrays,count,observe=observe,lease=lease)
    return dict(passed=all(c['original_native_equal'] and c['independent_numpy_equal']
                          and c['query_keys_bitwise_equal'] for c in checks),
        audited_events=len(checks),decode_steps=count,layers=list(layers),checks=checks,
        scope='Separate correctness audit; no timings or accuracy evidence; current queries are never replaced')


def _quantile(values, probability):
    if not values:
        return None
    values = sorted(values); x = (len(values)-1)*probability
    lower, upper = math.floor(x), math.ceil(x)
    return values[lower]+(values[upper]-values[lower])*(x-lower)


def benchmark(history, row, arrays, *, repeats=3, warmup_steps=8, lease=None):
    """Single-request cold-stream microbenchmark; use benchmark_stream for80.

    Current inputs are not preprojected. Every round resets the entire bounded
    state after a separate warmup. This helper intentionally has no preceding
    request prefix, so it must not substitute for the80-request stream table.
    """
    require(type(repeats) is int and repeats == 3 and type(warmup_steps) is int and warmup_steps == 8,
            'Use three repeats and eight actual decode warmup Tokens')
    count = validate_arrays(arrays); _row(row)
    require(tuple(history.layers) == TARGETS and history.lead == 1 and row['id'] not in history.coarse_ids,
            'Benchmark must use the held-out one-layer request and unchanged history')
    event_rows, token_rows, trials = [], [], []
    with _scope(history):
        for repeat in range(repeats):
            history.reset_stream()
            warm_started = time.perf_counter_ns()
            _episode(history,row,arrays,min(warmup_steps,count),lease=lease)
            warm_ms = (time.perf_counter_ns()-warm_started)/1e6
            history.reset_stream()
            result = _episode(history,row,arrays,count,measure=True,lease=lease)
            ready = [e[2]/1000 for e in result['events']]
            token_ms = [e[1]/1e6 for e in result['tokens']]
            for step,layer,elapsed,raw,valid in result['events']:
                event_rows.append(dict(request_id=row['id'],category=row['category'],round=repeat,
                    decode_step=step,target_layer=layer,cpu_ready_us=elapsed/1000,
                    raw_candidates=raw,valid_candidates=valid))
            for step,elapsed in result['tokens']:
                token_rows.append(dict(request_id=row['id'],category=row['category'],round=repeat,
                    decode_step=step,token_wall_ms=elapsed/1e6))
            trials.append(dict(request_id=row['id'],category=row['category'],round=repeat,
                decode_steps=count,predictions=len(ready),warmup_decode_steps=min(warmup_steps,count),
                warmup_ms=warm_ms,cpu_ready_mean_us=statistics.mean(ready) if ready else None,
                cpu_ready_p50_us=_quantile(ready,.5),cpu_ready_p95_us=_quantile(ready,.95),
                token_wall_mean_ms=statistics.mean(token_ms) if token_ms else None,
                token_wall_sum_ms=sum(token_ms) if token_ms else None,
                request_setup_ms=result['request_setup_ns']/1e6,
                request_retire_ms=result['request_retire_ns']/1e6,
                predictor_loop_wall_ms=result['predictor_loop_ns']/1e6,
                predictor_request_wall_ms=result['request_wall_ns']/1e6,
                status='complete' if count else 'no_decode_events'))
    return dict(passed=True,request_id=row['id'],category=row['category'],method=METHOD,
        arm=history.arm,decode_steps=count,repeats=repeats,events=event_rows,tokens=token_rows,trials=trials,
        consumer='CPU-usable Top6 IDs',execution='serial causal CPU replay',
        boundary='CPU inputs available -> query read/reveal/real-z rebuild -> native matching/compose/Gate -> CPU IDs; Token includes52 real reveals and complete true-Token commit',
        excluded='Disk read/decompression, once-per-worker history/Gate/index setup, warmup, audit/hash/log formatting, D2H, GPU model and expert H2D',
        actual_model_decode_overhead_measured=False)


def ordered_rows(rows, *, seed=17):
    """Freeze a shared request order without using labels or generation."""
    import random
    result = sorted(rows,key=lambda row: str(row['id']))
    require(len({row['id'] for row in result}) == len(result), 'Duplicate stream request')
    for row in result:
        _row(row)
    random.Random(seed).shuffle(result)
    return result


def benchmark_stream(history, rows, loader, *, repeats=3, warmup_steps=8, seed=17, lease=None, sink=None):
    """Three complete causal streams, coldFIFO at each round, no future prefix.

    Loader/decompression and aggregate formatting are outside request clocks;
    stream wall includes them and is reported separately. Current-query key
    formation, actual paired-vector reads, real-z reconstruction and each
    complete-Token publication remain within event/Token/request boundaries.
    ``sink(kind, row)`` can write bounded output after each measured request.
    """
    require(repeats == 3 and warmup_steps == 8, 'Keep frozen three rounds/eight warm Tokens')
    stream = ordered_rows(rows,seed=seed)
    require(bool(stream), 'An empty stream is not a benchmark')
    event_rows, token_rows, trials, rounds = [], [], [], []
    with _scope(history):
        for repeat in range(repeats):
            history.reset_stream(); warm_start=time.perf_counter_ns()
            warm = loader(stream[0]); n=validate_arrays(warm)
            _episode(history,stream[0],warm,min(n,warmup_steps),lease=lease)
            warm_ms=(time.perf_counter_ns()-warm_start)/1e6
            del warm
            history.reset_stream(); stream_start=time.perf_counter_ns(); load_ms=0.
            for position,row in enumerate(stream):
                check_lease(lease); load_start=time.perf_counter_ns()
                arrays=loader(row); count=validate_arrays(arrays)
                load_ms+=(time.perf_counter_ns()-load_start)/1e6
                start_records=history.state.size; start_sequence=history.state.sequence
                result=_episode(history,row,arrays,count,measure=True,lease=lease)
                ready=[e[2]/1000 for e in result['events']]
                token_ms=[e[1]/1e6 for e in result['tokens']]
                prefix=dict(request_id=row['id'],category=row['category'],arm=history.arm,
                            round=repeat,stream_position=position)
                records = {
                    'event':[dict(prefix,decode_step=d,target_layer=l,cpu_ready_us=ns/1000,
                                  raw_candidates=raw,valid_candidates=valid)
                             for d,l,ns,raw,valid in result['events']],
                    'token':[dict(prefix,decode_step=d,token_wall_ms=ns/1e6)
                             for d,ns in result['tokens']]}
                trial=dict(prefix,decode_steps=count,predictions=len(ready),
                    initial_fine_records=start_records,final_fine_records=history.state.size,
                    initial_publish_sequence=start_sequence,final_publish_sequence=history.state.sequence,
                    cpu_ready_mean_us=statistics.mean(ready) if ready else None,
                    cpu_ready_p50_us=_quantile(ready,.5),cpu_ready_p95_us=_quantile(ready,.95),
                    token_wall_mean_ms=statistics.mean(token_ms) if token_ms else None,
                    token_wall_sum_ms=sum(token_ms) if token_ms else None,
                    request_setup_ms=result['request_setup_ns']/1e6,
                    request_retire_ms=result['request_retire_ns']/1e6,
                    predictor_loop_wall_ms=result['predictor_loop_ns']/1e6,
                    predictor_request_wall_ms=result['request_wall_ns']/1e6,
                    status='complete' if count else 'no_decode_events')
                if sink is not None:
                    for kind,part in records.items():
                        for record in part:
                            sink(kind,record)
                    sink('trial',trial)
                else:
                    event_rows.extend(records['event']);token_rows.extend(records['token'])
                trials.append(trial);del arrays,result,records
            rounds.append(dict(arm=history.arm,round=repeat,requests=len(stream),warmup_ms=warm_ms,
                actual_warmup_decode_steps=min(n,warmup_steps),trace_loading_validation_ms=load_ms,
                stream_inclusive_wall_ms=(time.perf_counter_ns()-stream_start)/1e6,
                final_fine_records=history.state.size,final_publish_sequence=history.state.sequence))
    return dict(passed=True,arm=history.arm,ordered_request_ids=[row['id'] for row in stream],
        repeats=repeats,events=event_rows,tokens=token_rows,trials=trials,rounds=rounds,
        fixed_coarse_records=1024,fifo_capacity=64 if history.arm=='coarse_fifo64' else 0,
        fifo_reset_policy='empty before each whole stream; persists across requests within stream',
        consumer='CPU-usableTop6 IDs',execution='serial causal CPU replay',
        actual_model_decode_overhead_measured=False,
        boundary='Each CPU-ready prediction includes native projection/match/value/compose/route; Token additionally includes true-branch capture and complete-Token commit; request includes request setup/retirement',
        excluded='D2H/model/expertH2D not measured; trace load/validation, worker setup and warmup excluded from request clocks and separately recorded')
