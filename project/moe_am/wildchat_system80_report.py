"""Single-arm eighty-request WildChat report, including diagnostic overhead.

No model, prediction, native build or GPU work is performed here.  The old
system report supplies only stateless parsing/one-request aggregation helpers;
its multi-arm/repeated-run reporting is never invoked.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import struct

from .common import digest, read_json, sha_file
from .wildchat_system_report import (
    CATEGORIES, LAYER_METRICS, PREDICTION_METRICS, REQUEST_METRICS,
    require, number, integer, boolean, mean, quantile, balanced, distribution,
    flatten_trial, prediction_request_layers, diagnostic_request_layers,
    copy_request_layers, _safe, _csv, _csv_bytes, _write_once)

ARM = 'fifo'
SCOPES = ('main', 'first_decode')
TARGETS = tuple(range(2, 27))


def request_tables(trials, identities, *, categories=CATEGORIES):
    require(trials and len(trials) == len(identities), 'Exactly one real request for every fixed input is required')
    seen, requests = set(), []
    for trial in trials:
        row = flatten_trial(trial); rid = row['request_id']
        require(rid in identities and rid not in seen and row['arm'] == ARM and row['round'] == 0
                and row['category'] == identities[rid]['category'], 'Repeated, foreign or wrong-method request')
        require(trial.get('transfer_wait_scope_installed') is True,
                'All eighty requests use the same declared diagnostic instrumentation')
        seen.add(rid); requests.append(row)
    require(seen == set(identities), 'All inputs must remain in the single-run report')
    summary = []
    for category in ('all', *categories):
        own = requests if category == 'all' else [r for r in requests if r['category'] == category]
        row = dict(arm=ARM, category=category, requests=len(own), runs_per_request=1,
            decode_requests=sum(r['decode_steps'] > 0 for r in own),
            predictions_measured_requests=sum(r['cpu_ready_mean_us'] is not None for r in own),
            actual_decode_steps=sum(r['decode_steps'] for r in own),
            **{m: balanced(own, m, categories) if category == 'all' else mean(r[m] for r in own)
               for m in REQUEST_METRICS},
            timing_scope='Single actual instrumented run; request/decode include block, clock, CPU-call and wait probes',
            weighting='Requests equal within category, categories equal' if category == 'all' else 'Requests equal')
        for metric in ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'text_ready_ms', 'tail_drain_ms'):
            values = [r[metric] for r in own if r[metric] is not None]
            row[metric+'_request_p50'] = quantile(values, .5)
            row[metric+'_request_p95'] = quantile(values, .95)
        row['request_distribution_scope'] = 'Descriptive unweighted distribution of available single-request values; no bootstrap or repeat averaging'
        summary.append(row)
    return requests, summary


def layer_tables(cells, *, categories=CATEGORIES):
    metrics = tuple(m+'_'+s for m in LAYER_METRICS for s in ('mean', 'p50', 'p95'))
    result = []
    for layer in range(27):
        own = [r for r in cells if r['layer'] == layer]
        require(len({r['request_id'] for r in own}) == len(own), 'A request/layer was recorded twice')
        result.append(dict(arm=ARM, layer=layer, requests=len(own), actual_events=sum(r['events'] for r in own),
            calibrated_ready_events=sum(r['calibrated_ready_events'] for r in own),
            unknown_ready_events=sum(r['unknown_ready_events'] for r in own),
            measured_categories=len({r['category'] for r in own if r['block_device_elapsed_ms_mean'] is not None}),
            **{m: balanced(own, m, categories) for m in metrics},
            ffn_type='dense_ffn' if layer == 0 else 'moe',
            device_scope='Complete model-stream CUDA event envelope, including waits and CPU submission gaps; not kernel-only',
            cpu_scope='Host entry to return submission envelope; not GPU completion',
            weighting='Within-request Token distribution, then requests and categories equal; not pooled event quantiles'))
    return result


def prediction_tables(cells, *, categories=CATEGORIES):
    metrics = tuple(m+'_'+s for m in PREDICTION_METRICS for s in ('mean', 'p50', 'p95'))
    result = []
    for layer in (None, *TARGETS):
        own = [r for r in cells if layer is None or r['layer'] == layer]
        result.append(dict(arm=ARM, layer=layer, request_layer_cells=len(own),
            events=sum(r['events'] for r in own), **{m: balanced(own, m, categories) for m in metrics},
            cpu_core_call_measured=any(r['core_cpu_ms_mean'] is not None for r in own),
            cpu_real_z_call_measured=any(r['real_z_cpu_ms_mean'] is not None for r in own),
            core_scope='Actual CpuFineRequest.first call: projection/match/compose/gamma/Gate, original validation and staging; excludes queue/D2H/sink',
            real_z_scope='Target2 accepts the true z1 seed; later targets perform sequential BF16 real-residual reconstruction',
            isolated_arithmetic_unmeasured=True,
            weighting='Within-request/layer event distribution, then request-layer cells and categories equal'))
    return result


def copy_tables(cells, pooled, *, categories=CATEGORIES):
    metrics = ('physical_copies', 'physical_bytes', 'copy_cuda_sum_ms', 'model_sync_sum_ms')+tuple(
        name+'_'+s for name in ('copy_cuda_ms', 'host_submit_ms', 'model_sync_ms') for s in ('mean', 'p50', 'p95'))
    result = []
    for phase in ('prefill', 'decode'):
        for kind in ('demand', 'prefetch'):
            for layer in range(1, 27):
                own = [r for r in cells if (r['phase'], r['kind'], r['layer']) == (phase, kind, layer)]
                durations = pooled.get((phase, kind, layer), [])
                result.append(dict(arm=ARM, phase=phase, kind=kind, layer=layer, requests=len(own),
                    physical_copies_total=sum(r['physical_copies'] for r in own),
                    physical_bytes_total=sum(r['physical_bytes'] for r in own),
                    **{m: balanced(own, m, categories) for m in metrics},
                    copy_cuda_per_physical_expert_mean_ms=mean(durations),
                    copy_cuda_per_physical_expert_p50_ms=quantile(durations, .5),
                    copy_cuda_per_physical_expert_p95_ms=quantile(durations, .95),
                    interpretation='Physical-copy CUDA resource interval; not exposed main-path stall. CPU synchronize is a measured owner-thread subpath only.',
                    host_submit_duration_measured=False))
    return result


def quality_request(events, *, request_id, category, count):
    require(len(events) == count*25, 'Actual expert prediction coverage differs from real decode')
    by_layer, by_request = [], []
    for scope in SCOPES:
        selected = [e for e in events if (e['decode_step'] == 0) == (scope == 'first_decode')]
        for layer in TARGETS:
            own = [e for e in selected if e['target_layer'] == layer]
            by_layer.append(dict(request_id=request_id, category=category, arm=ARM, scope=scope, layer=layer,
                n_events=len(own), **{m: mean(e[m] for e in own) for m in ('recall_at_6', 'exact_match', 'fallback_rate')}))
        own = [r for r in by_layer if r['scope'] == scope and r['n_events']]
        by_request.append(dict(request_id=request_id, category=category, arm=ARM, scope=scope,
            n_events=len(selected), **{m: mean(r[m] for r in own) for m in ('recall_at_6', 'exact_match', 'fallback_rate')}))
    return by_layer, by_request


def quality_summary(requests, *, categories=CATEGORIES):
    result = []
    for scope in SCOPES:
        for category in ('all', *categories):
            own = [r for r in requests if r['scope'] == scope and (category == 'all' or r['category'] == category)]
            result.append(dict(arm=ARM, scope=scope, category=category, requests=len(own),
                valid_requests=sum(r['n_events'] > 0 for r in own), n_events=sum(r['n_events'] for r in own),
                **{m: balanced(own, m, categories) if category == 'all' else mean(r[m] for r in own)
                   for m in ('recall_at_6', 'exact_match', 'fallback_rate')},
                uncertainty='Single instrumented cohort; no repeated-run, LRU pairing or paired bootstrap'))
    return result


def _optional_json(value):
    return None if value in (None, '') else json.loads(value)


def _native_sha(metadata, root, source):
    packet = metadata['compact']; path = _safe(root, packet['path'])
    source(path, packet['sha256'], json_value=False)
    with gzip.open(path, 'rb') as stream: raw = stream.read((32 << 20)+1)
    require(len(raw) <= 32 << 20 and hashlib.sha256(raw).hexdigest() == packet['raw_sha256'],
            'Original native expert label packet changed')
    require(len(raw) >= 8, 'Original label packet lacks its tensor header')
    size = struct.unpack_from('<Q', raw)[0]
    require(0 < size <= 1 << 20 and 8+size <= len(raw), 'Original label tensor header exceeds bounds')
    header = json.loads(raw[8:8+size]); spec = header['expert_ids']
    require(spec['dtype'] == 'I64' and spec['shape'] == [metadata['n_decode'], 26, 6], 'Native Top6 label shape changed')
    lo, hi = spec['data_offsets']
    require(0 <= lo <= hi <= len(raw)-8-size and hi-lo == metadata['n_decode']*26*6*8,
            'Original native expert label byte range changed')
    return hashlib.sha256(raw[8+size+lo:8+size+hi]).hexdigest()


def _prediction_quality(actual, reference, count, rid, category):
    expected = {(t, l) for t in range(count) for l in TARGETS}; refs = {}
    for event in reference:
        key = integer(event['decode_step']), integer(event['target_layer'])
        require(key not in refs and event['request_id'] == rid, 'Repeated/cross-request CPU reference')
        refs[key] = event
    require(set(refs) == expected, 'Reference must retain every actual decode and target')
    seen, quality = set(), []
    for event in actual:
        key = integer(event['step']), integer(event['layer']); require(key in refs and key not in seen, 'Repeated/unexpected live prediction')
        seen.add(key); ref = refs[key]; ids = _optional_json(event['ids']); truth = _optional_json(ref['native_selected_experts'])
        candidate, old_candidate = _optional_json(event['candidate']), _optional_json(ref['candidate'])
        coordinate = lambda c: None if c is None else (c['request_id'], c['decode_step'])
        require(isinstance(ids, list) and len(set(ids)) == len(ids) == 6 and all(type(i) is int and 0 <= i < 64 for i in ids)
                and set(ids) == set(_optional_json(ref['predicted_experts']))
                and coordinate(candidate) == coordinate(old_candidate)
                and (event['fallback_reason'] or None) == (ref['fallback_reason'] or None),
                'Actual candidate/fallback/Top6 differs from the same-order CPU reference')
        overlap = len(set(ids) & set(truth))
        quality.append(dict(request_id=rid, category=category, arm=ARM, decode_step=key[0], target_layer=key[1],
            recall_at_6=overlap/6, exact_match=int(overlap == 6), fallback_rate=int(bool(event['fallback_reason']))))
    require(seen == expected, 'Live predictions dropped a real event')
    return quality


def report(experiment):
    """Aggregate only this campaign's eighty actual instrumented FIFO requests."""
    root = Path(experiment.ROOT); cfg = experiment.config(); sources = {}
    def source(path, expected=None, *, json_value=True):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), 'Missing regular report source: '+str(path))
        actual = sha_file(path)
        require(expected is None or actual == expected, 'Report source SHA changed: '+str(path))
        require(str(path) not in sources or sources[str(path)] == actual, 'Source changed during report')
        sources[str(path)] = actual
        return read_json(path) if json_value else None
    input_path = Path(cfg['inputs_path']); source(input_path, cfg['inputs_sha256'], json_value=False)
    with input_path.open(encoding='utf-8') as stream:
        inputs = [json.loads(line) for line in stream if line.strip()]
    identities = {r['id']: dict(category=r['category']) for r in inputs}
    require(len(inputs) == len(identities) == 80
            and Counter(r['category'] for r in inputs) == Counter({c: 10 for c in CATEGORIES}),
            'Reuse the same eighty reviewed inputs, ten per category')
    order = cfg['request_ids']
    require(len(order) == len(set(order)) == 80 and set(order) == set(identities)
            and [identities[rid]['category'] for rid in order] == list(CATEGORIES)*10,
            'Every actual request cycle must alternate the eight fixed categories')
    prepare_path = Path(cfg['reference_prepare_path'])
    prepare = source(prepare_path, cfg['reference_prepare_sha256'])
    require(prepare['passed'] is True and prepare['identity'] == digest(prepare['binding'])
            and prepare['binding']['ordered_request_ids'] == order
            and prepare['binding']['coarse_records'] == 1024 and prepare['binding']['fifo_capacity'] == 64,
            'Reference is the completed same-order coarse1024/FIFO64 CPU preparation')
    require(set(prepare['request_refs']['fifo']) == set(identities), 'CPU reference must retain all eighty requests')
    for rel, expected in prepare['outputs'].items(): source(_safe(prepare_path.parent, rel), expected, json_value=False)
    capture_path = Path(cfg['collection_path'])
    capture = source(capture_path, cfg['collection_sha256']); native, label_sha = {}, {}
    for item in capture['requests']:
        metadata = source(item['metadata_path'], item['metadata_sha256']); rid = metadata['id']
        require(rid in identities and rid not in native and metadata['category'] == identities[rid]['category']
                and metadata['n_decode'] == item['n_decode'] and metadata['passed'] is True,
                'Original native input/label identity differs')
        native[rid] = metadata
        label_sha[rid] = _native_sha(metadata, capture_path.parent, source)
    require(set(native) == set(identities), 'All eighty native trajectories are required')
    manifest = source(root/'timing/complete.json'); binding = manifest['binding']
    require(manifest['passed'] is True and manifest['actual_cuda'] is True and manifest['resources_closed'] is True
            and manifest['identity'] == digest(binding) and binding['config_identity'] == cfg['identity']
            and binding['ordered_request_ids'] == order and binding['rounds'] == 1
            and binding['CPU_reference_identity'] == prepare['identity']
            and binding['CPU_reference_receipt_sha256'] == cfg['reference_prepare_sha256']
            and manifest['formal_timing'] is False and manifest['measured_with_probes'] is True
            and manifest['diagnostic_probe_enabled'] is True,
            'Only the declared single instrumented eighty-request panel may be reported')
    require(manifest['trials'] == len(manifest['requests']) == 80
            and [(r['request_id'], r['arm'], r['round']) for r in manifest['requests']]
            == [(rid, ARM, 0) for rid in order], 'No extra method, repetition, warmup or missing real request')
    adapter = source(root/'adapter.json')
    require(adapter['passed'] is True and adapter['exact_reverse_verified'] is True
            and adapter['config_identity'] == cfg['identity']
            and adapter['new_GPU_warmup_requests'] == adapter['new_GPU_smoke_requests'] == adapter['new_CPU_accuracy_replays'] == 0,
            'Single-run adapter must not secretly add requests or new replay experiments')
    trials, layer_cells, prediction_cells, copy_cells, quality_layers, quality_requests, clocks = [], [], [], [], [], [], []
    pooled_copies = defaultdict(list)
    for item in manifest['requests']:
        path = _safe(root/'timing', item['metadata_path']); complete = source(path, item['metadata_sha256']); folder = path.parent
        require(complete['passed'] is True and complete['identity'] == manifest['identity'], 'Submitted real request changed')
        trial = source(_safe(folder, complete['trial_path']), complete['trial_sha256'])
        for key in ('request_id', 'arm', 'round'):
            require(trial[key] == complete[key] == item[key], 'Trial/manifest identity changed: '+key)
        for rel, expected in complete['files'].items(): source(_safe(folder, rel), expected, json_value=False)
        rid = trial['request_id']; require(trial['category'] == identities[rid]['category']
            and trial['arm'] == ARM and trial['round'] == 0, 'Wrong single-run method or category')
        require(trial['generated_token_ids'] == native[rid]['generated_token_ids']
                and trial['stop_reason'] == native[rid]['stop_reason']
                and trial['decode_steps'] == native[rid]['n_decode']
                and trial['native_expert_sha256'] == label_sha[rid], 'Native generation, stop or expert labels changed')
        require(trial['transfer_wait_scope_installed'] is True, 'All requests must use the declared probe scope')
        trials.append(trial); count = trial['decode_steps']
        actual = list(_csv(folder/'predictions.csv.gz'))
        ref = prepare['request_refs']['fifo'][rid]
        source(ref['event_path'], ref['event_sha256'], json_value=False)
        events = _prediction_quality(actual, _csv(ref['event_path']), count, rid, trial['category'])
        qlayers, qrequests = quality_request(events, request_id=rid, category=trial['category'], count=count)
        quality_layers.extend(qlayers); quality_requests.extend(qrequests)
        predicted = list(_csv(folder/'profile_predictions.csv.gz'))
        require(len(predicted) == len(actual) == count*25, 'Predictor profile must cover every actual target exactly once')
        for raw, observed in zip(actual, predicted):
            require((integer(raw['step']), integer(raw['layer'])) == (integer(observed['step']), integer(observed['layer'])),
                    'CPU prediction component is associated with a different event')
            for name in ('enqueued_ns', 'worker_started_ns', 'cpu_result_ready_ns'):
                require(integer(raw[name]) == integer(observed[name]), 'Profile/actual CPU delivery boundaries differ')
            for prefix in ('core_cpu', 'real_z_cpu'):
                value = number(observed.get(prefix+'_ms'))
                if value is not None:
                    start, end = integer(observed[prefix+'_start_ns']), integer(observed[prefix+'_end_ns'])
                    require(start <= end and math.isclose(value, (end-start)/1e6, rel_tol=1e-10, abs_tol=1e-12),
                            'Actual CPU call duration differs from its recorded boundaries')
        prediction_cells.extend(prediction_request_layers(predicted, request_id=rid, category=trial['category'], arm=ARM, repeat=0))
        layer_cells.extend(diagnostic_request_layers(_csv(folder/'layers.csv.gz'), request_id=rid,
            category=trial['category'], arm=ARM, count=count))
        copied = list(_csv(folder/'copies.csv.gz'))
        for kind in ('demand', 'prefetch'):
            decode = [r for r in copied if r['phase'] == 'decode' and r['kind'] == kind]
            require(len(decode) == trial['copy_summary'][kind+'_copies'], 'Actual physical copy counts differ')
        for row in copied:
            pooled_copies[row['phase'], row['kind'], integer(row['layer'])].append(number(row['gpu_stream_ms']))
        copy_cells.extend(copy_request_layers(copied, request_id=rid, category=trial['category'], arm=ARM,
                                             repeat=0, wait_scope_installed=True))
        clock = source(folder/'profile_clock.json')
        clocks.append(dict(request_id=rid, category=trial['category'], valid=clock.get('valid') is True,
                           failure_reason=clock.get('failure_reason')))
    requests, summaries = request_tables(trials, identities)
    layers, predictions, transfers = layer_tables(layer_cells), prediction_tables(prediction_cells), copy_tables(copy_cells, pooled_copies)
    quality = quality_summary(quality_requests)
    for row in quality:
        if row['category'] == 'all':
            expected = prepare['accuracy']['fifo'][row['scope']]
            for metric in ('recall_at_6', 'exact_match', 'fallback_rate'):
                a, b = row[metric], number(expected[metric])
                require((a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)),
                        'Actual live accuracy differs from the same-order reference')
    execution = dict(requests=80, actual_decode_steps=sum(t['decode_steps'] for t in trials), runs_per_request=1,
        continuous_wall_seconds=manifest.get('continuous_wall_seconds'), worker_wall_seconds=manifest.get('worker_wall_seconds'),
        recovery_prefix_cpu_replay_seconds=manifest.get('recovery_or_diagnostic_prefix_cpu_replay_seconds'),
        sampled_GPU_peak_bytes=manifest.get('memory', {}).get('max_sampled_device_used_bytes'),
        setup_seconds=source(root/'timing/setup.json').get('model_setup_seconds'),
        scope='Instrumented single-arm run; phase wall may include prefix restoration after interruption; no throughput inferred from a resumed partial phase')
    outputs = {'request_results.csv': _csv_bytes(requests), 'summary.csv': _csv_bytes(summaries),
        'layer_by_request.csv': _csv_bytes(layer_cells), 'layer_summary.csv': _csv_bytes(layers),
        'layer_panels.csv': _csv_bytes([r for r in layers if r['layer'] in (2, 12, 25)]),
        'prediction_by_request_layer.csv': _csv_bytes(prediction_cells), 'prediction_summary.csv': _csv_bytes(predictions),
        'copy_by_request_layer.csv': _csv_bytes(copy_cells), 'copy_summary.csv': _csv_bytes(transfers),
        'accuracy_by_request.csv': _csv_bytes(quality_requests), 'accuracy_by_request_layer.csv': _csv_bytes(quality_layers),
        'accuracy_summary.csv': _csv_bytes(quality), 'clock_status.csv': _csv_bytes(clocks),
        'execution.csv': _csv_bytes([execution]),
        'RESULTS.txt': _text(summaries, quality, layers, predictions, transfers, clocks).encode('utf-8')}
    out = root/'report'
    for name, payload in outputs.items(): _write_once(out/name, payload, experiment.budget)
    require(all(sha_file(path) == expected for path, expected in sources.items()), 'Single-run report sources changed during reading')
    result = dict(passed=True, identity=cfg['identity'], timing_identity=manifest['identity'],
        reference_prepare_identity=prepare['identity'], actual_requests=80, actual_arms=[ARM], runs_per_request=1,
        measured_with_probes=True, LRU_baseline_measured=False, paired_speedup_or_bootstrap_measured=False,
        actual_live_accuracy_scored=True, native_generation_and_I64_labels_equal=True,
        source_sha256=sha_file(__file__), input_files=sources,
        outputs={name: hashlib.sha256(payload).hexdigest() for name, payload in outputs.items()},
        CPU_submission_not_GPU_completion=True, components_not_summed_to_elapsed_wall=True,
        isolated_arithmetic_and_exact_GPU_stall_unmeasured=True)
    _write_once(out/'complete.json', (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode(), experiment.budget)
    return result


def _text(summary, quality, layers, predictions, transfers, clocks):
    def f(value): return '未测/无有效事件' if value is None else f'{value:.3f}'
    row = next(r for r in summary if r['category'] == 'all')
    main = next(r for r in quality if r['category'] == 'all' and r['scope'] == 'main')
    lines = ['DeepSeek-V2-Lite：WildChat八类交替输入，当前优化粗库＋FIFO64单组80次', '',
        '每类10题，每题实际执行一次。固定粗库1024、FIFO64、提前一层Top6 CPU联合检索；'
        '真实模型保持原生路由。无本轮LRU对照、无三轮重复，也没有额外GPU预热或smoke。',
        '全部80次请求都开启逐block、时钟、CPU调用和搬运等待诊断。以下request/decode时间包含执行区间内的probe成本，'
        '不能与之前无探针结果相减或声称加速。外围probe安装、边界时钟校准、解析及写盘另在phase墙钟中体现。', '',
        f"完整请求均值 {f(row['request_ms'])} ms；请求分布P50 {f(row['request_ms_request_p50'])} / P95 {f(row['request_ms_request_p95'])} ms。",
        f"decode均值 {f(row['decode_ms_per_token'])} ms/真实decode Token；有效请求{row['decode_requests']}/{row['requests']}。",
        f"主集实际Recall@6 {f(None if main['recall_at_6'] is None else main['recall_at_6']*100)}%；完整Top6命中率"
        f"{f(None if main['exact_match'] is None else main['exact_match']*100)}%。已逐事件核对同交替顺序CPU参考，首decode单列。", '',
        '目标层 | 模型流完整block CUDA跨度均值ms | CPU提交均值ms | 条件GPU结束就绪均值ms']
    for item in layers:
        if item['layer'] in (2, 12, 25):
            lines.append(' | '.join([str(item['layer']), f(item['block_device_elapsed_ms_mean']),
                f(item['cpu_submit_ms_mean']), f(item['cpu_to_gpu_end_ready_ms_mean'])]))
    lines += ['', '目标层 | 实际CPU预测调用均值/P50/P95 ms | 真实z推进均值ms | 排队均值ms | 入队至ID就绪均值ms']
    for item in predictions:
        if item['layer'] in (None, 2, 12, 25):
            lines.append(' | '.join(['全层等权' if item['layer'] is None else str(item['layer']),
                '/'.join(f(item['core_cpu_ms_'+s]) for s in ('mean', 'p50', 'p95')), f(item['real_z_cpu_ms_mean']),
                f(item['queue_wait_ms_mean']), f(item['cpu_enqueue_to_ready_ms_mean'])]))
    lines += ['', f"decode每请求实际按需复制 {f(row['demand_copies'])} 次，预取复制 {f(row['prefetch_copies'])} 次；"
        f"总计 {f(row['total_copies'])} 次。全部prefill/decode及物理层复制次数、字节和实际单专家CUDA搬运分布见copy_summary.csv。",
        'copy_cuda_per_physical_expert列按实际复制事件统计；其他层级均值先Token内/请求内归约再请求及八类等权。'
        'CUDA复制区间是资源耗时，模型线程copy.synchronize只覆盖显式同步子路径，都不能冒充完整GPU停顿。'
        '只有submit_ns时间点时，host提交持续时间仍未测。', '',
        '完整物理0–26层见layer_summary.csv，第0层是dense FFN。block CUDA跨度包括等待和主机提交间隙，不是纯kernel计算；'
        'CPU入口至forward返回只表示提交跨度。GPU就绪时间仅在条件CPU/GPU时钟校准成立时给出，失败保持NA。',
        f"时钟有效请求 {sum(r['valid'] for r in clocks)}/{len(clocks)}；逐请求误差界见layer_by_request.csv及原profile_clock.json。",
        'CPU core是CpuFineRequest.first入口至返回，包含查询/匹配/合成/gamma/Gate及原检查和staging，不含queue/D2H/sink；'
        '真实z推进单独列出，目标2为接收z1种子，之后才BF16逐次重建。worker跨度仍包括D2H等等待，不能当裸算术耗时。',
        '这些区间可以并行重叠，不能把预测、block和搬运分项相加当作完整墙钟。请求分布只作描述，不做配对LRU差值或三轮bootstrap。']
    return '\n'.join(lines)+'\n'
