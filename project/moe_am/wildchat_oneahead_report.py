"""Read-only evidence aggregation for the fixed WildChat coarse/FIFO64 study.

No model, native predictor, Torch, GPU or scientific stage is run here.  Missing
events stay missing.  Bootstrap units are complete requests, stratified by the
eight fixed categories, with the same paired draws for both arms and metrics.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import uuid

from .common import digest, now, read_json, sha_file

ARMS = ('coarse_only', 'coarse_fifo64')
SCOPES = ('main', 'first_decode')
TARGETS = tuple(range(2, 27))
METRICS = ('recall_at_6', 'exact_match')
EXTRA_METRICS = ('fallback_rate', 'mean_raw_candidates', 'mean_valid_candidates',
                 'fine_selected_rate', 'coarse_selected_rate')
REPETITIONS, SEED = 2000, 17


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, *, integer=False):
    if value is None or value == '':
        return None
    require(not isinstance(value, bool), 'Boolean is not a numeric statistic')
    answer = int(value) if integer else float(value)
    require(math.isfinite(answer), 'Nonfinite report statistic')
    if integer:
        require(str(answer) == str(value) or answer == value, 'Nonintegral count')
    return answer


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _quantile(values, q):
    if not values:
        return None
    values = sorted(values); x = (len(values)-1)*q
    lo, hi = math.floor(x), math.ceil(x)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


def balanced_mean(records, metric, categories):
    """Category equal, then request equal; no zero imputation."""
    grouped = {category: [] for category in categories}
    for row in records:
        require(row['category'] in grouped, 'Unknown report category')
        if row.get(metric) is not None:
            grouped[row['category']].append(row[metric])
    if any(not values for values in grouped.values()):
        return None
    return statistics.mean(statistics.mean(grouped[c]) for c in categories)


def bootstrap_pairs(coarse, fifo, categories, *, repetitions=REPETITIONS, seed=SEED):
    """FIFO minus coarse, whole-request paired bootstrap in fixed strata.

    In each resample, missing request values remain absent.  A category with no
    valid pair makes that overall draw unavailable, rather than equal to zero.
    """
    require(type(repetitions) is int and repetitions > 0 and type(seed) is int,
            'Positive bootstrap repetitions and integer seed required')
    a = {r['request_id']: r for r in coarse}; b = {r['request_id']: r for r in fifo}
    require(len(a) == len(coarse) and len(b) == len(fifo) and set(a) == set(b),
            'Paired accuracy must retain identical unique request IDs')
    by_category = {c: [] for c in categories}
    paired = {}
    for rid in sorted(a):
        require(a[rid]['category'] == b[rid]['category'] and a[rid]['category'] in by_category,
                'Paired request category changed')
        category = a[rid]['category']; by_category[category].append(rid)
        paired[rid] = dict(category=category, **{metric:
            None if a[rid].get(metric) is None or b[rid].get(metric) is None
            else b[rid][metric]-a[rid][metric] for metric in METRICS})
    require(all(by_category.values()), 'Retain request identities in every category')
    samples = {(category, metric): [] for category in ('all', *categories) for metric in METRICS}
    rng = random.Random(seed)
    for _ in range(repetitions):
        sampled = {c: [rng.choice(by_category[c]) for _ in by_category[c]] for c in categories}
        for metric in METRICS:
            means = {c: _mean(paired[rid][metric] for rid in sampled[c]) for c in categories}
            for category in categories:
                if means[category] is not None: samples[category, metric].append(means[category])
            if all(v is not None for v in means.values()):
                samples['all', metric].append(statistics.mean(means.values()))
    result = []
    for category in ('all', *categories):
        ids = sorted(a) if category == 'all' else by_category[category]
        own = [paired[rid] for rid in ids]
        for metric in METRICS:
            point = balanced_mean(own, metric, categories) if category == 'all' else _mean(r[metric] for r in own)
            values = samples[category, metric]
            result.append(dict(category=category, metric=metric, requests_total=len(ids),
                paired_requests=sum(r[metric] is not None for r in own),
                estimate_fifo_minus_coarse=point,
                ci_low=_quantile(values, .025) if point is not None else None,
                ci_high=_quantile(values, .975) if point is not None else None,
                valid_bootstrap_draws=len(values), bootstrap_repetitions=repetitions, seed=seed,
                weighting='8 categories equal, requests equal within category' if category == 'all' else 'requests equal',
                missing_reason=None if point is not None else 'No valid paired events in at least one required category',
                limitation='Conditional on this fixed causal stream; complete requests are the resampling units'))
    return result


def accuracy_tables(request_rows, layer_rows, categories):
    summary, by_category, by_layer, paired = [], [], [], []
    def aggregate(rows, *, arm, scope, category='all', layer=None):
        own = [r for r in rows if category == 'all' or r['category'] == category]
        metrics = {metric: balanced_mean(own, metric, categories) if category == 'all'
                   else _mean(r.get(metric) for r in own) for metric in (*METRICS, *EXTRA_METRICS)}
        return dict(arm=arm, scope=scope, category=category, target_layer=layer,
            requests_total=len(own), valid_requests=sum(r['n_events'] > 0 for r in own),
            zero_event_requests=sum(r['n_events'] == 0 for r in own),
            recall_valid_requests=sum(r.get('recall_at_6') is not None for r in own),
            exact_valid_requests=sum(r.get('exact_match') is not None for r in own),
            n_events=sum(r['n_events'] for r in own),
            weighting='8 categories equal; within each category requests equal' if category == 'all' else 'requests equal',
            missing_reason=('No valid events or missing metric in a required category'
                if any(metrics[m] is None for m in METRICS) else
                'Some event-bearing requests lack a metric; valid metric denominators are explicit'
                if any(r['n_events'] and any(r.get(m) is None for m in METRICS) for r in own) else None), **metrics)
    for scope in SCOPES:
        for arm in ARMS:
            own = [r for r in request_rows[arm] if r['scope'] == scope]
            summary.append(aggregate(own, arm=arm, scope=scope))
            for category in categories:
                by_category.append(aggregate(own, arm=arm, scope=scope, category=category))
            for layer in TARGETS:
                part = [r for r in layer_rows[arm] if r['scope'] == scope and r['target_layer'] == layer]
                by_layer.append(aggregate(part, arm=arm, scope=scope, layer=layer))
        contrast = bootstrap_pairs([r for r in request_rows[ARMS[0]] if r['scope'] == scope],
                                   [r for r in request_rows[ARMS[1]] if r['scope'] == scope], categories)
        paired.extend(dict(scope=scope, **r) for r in contrast)
    return summary, by_category, by_layer, paired


def _safe(root, relative):
    root = Path(root).resolve(); token = Path(relative)
    require(not token.is_absolute(), 'Evaluation output paths must be relative')
    path = root/token
    require(path.resolve().is_relative_to(root) and not path.is_symlink(), 'Output path escaped its root')
    return path


def _read_accuracy(path, *, layer, categories, identities):
    with path.open(newline='', encoding='utf-8') as stream:
        raw = list(csv.DictReader(stream))
    required = {'request_id', 'category', 'scope', 'n_events', *METRICS}
    if layer: required.add('target_layer')
    require(bool(raw) and required <= set(raw[0]), 'Accuracy CSV lacks required fields: '+str(path))
    result, keys = [], set()
    for row in raw:
        rid, category, scope = row['request_id'], row['category'], row['scope']
        require(rid in identities and category == identities[rid]['category'] and category in categories
                and scope in SCOPES, 'Accuracy CSV request/category/scope changed')
        count = _number(row['n_events'], integer=True)
        require(count is not None and count >= 0, 'Invalid accuracy event count')
        target = _number(row['target_layer'], integer=True) if layer else None
        require(not layer or target in TARGETS, 'Only physical target2..26 is allowed')
        key = (rid, scope, target)
        require(key not in keys, 'Duplicate request/scope/layer statistic'); keys.add(key)
        expected = (1 if identities[rid]['n_decode'] else 0) if scope == 'first_decode' else max(0, identities[rid]['n_decode']-1)
        require(count == expected*(1 if layer else 25), 'Accuracy events do not match real decode coverage')
        value = dict(request_id=rid, category=category, scope=scope, n_events=count)
        if layer: value['target_layer'] = target
        for metric in (*METRICS, *EXTRA_METRICS):
            number = _number(row.get(metric))
            require(number is None or count > 0, 'Zero-event request cannot have fabricated statistics')
            if metric in (*METRICS, 'fallback_rate', 'fine_selected_rate', 'coarse_selected_rate'):
                require(number is None or 0 <= number <= 1, 'Accuracy/rate must lie in0..1')
            value[metric] = number
        result.append(value)
    wanted = {(rid, scope, target) for rid in identities for scope in SCOPES
              for target in (TARGETS if layer else (None,))}
    require(keys == wanted, 'Accuracy CSV dropped a request, scope or physical layer')
    return result


def _check_request_layer_means(request_rows, layer_rows):
    index = defaultdict(list)
    for row in layer_rows: index[row['request_id'], row['scope']].append(row)
    for row in request_rows:
        own = index[row['request_id'], row['scope']]
        require(row['n_events'] == sum(r['n_events'] for r in own), 'Request/layer event totals disagree')
        for metric in (*METRICS, *EXTRA_METRICS):
            expected = _mean(r.get(metric) for r in own if r['n_events'])
            actual = row.get(metric)
            require((expected is None and actual is None) or
                    (expected is not None and actual is not None and math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-12)),
                    'Request statistic was not averaged over its valid layers: '+metric)


def _csv_bytes(rows):
    rows = list(rows)
    stream = io.StringIO(newline='')
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def _write_once(path, payload, budget):
    path = Path(path)
    if path.exists():
        require(not path.is_symlink() and path.read_bytes() == payload, 'Existing report differs; do not overwrite')
        return
    budget(len(payload)); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists(): temporary.unlink()


def _percent(value):
    return '缺失' if value is None else f'{100*value:.3f}%'


def _paired_text(row):
    if row['estimate_fifo_minus_coarse'] is None:
        return '缺失（'+row['missing_reason']+'）'
    interval = ('不可计算（有效bootstrap抽样为空）' if row['ci_low'] is None or row['ci_high'] is None
                else f"[{row['ci_low']*100:+.3f}, {row['ci_high']*100:+.3f}]")
    return (f"{row['estimate_fifo_minus_coarse']*100:+.3f} 个百分点，95%区间{interval}，"
            f"有效配对请求{row['paired_requests']}/{row['requests_total']}")


def _cpu_table(evaluation_root, complete, categories, identities):
    fields = ('cpu_ready_mean_us', 'cpu_ready_p50_us', 'cpu_ready_p95_us',
              'token_wall_mean_ms', 'predictor_request_wall_ms', 'request_setup_ms',
              'request_retire_ms', 'predictor_loop_wall_ms')
    rows = []
    for arm in ARMS:
        relative = 'benchmark/'+arm+'/by_request.csv'
        if relative not in complete['outputs']:
            rows.append(dict(arm=arm, scope='all_real_decode', requests_total=len(identities),
                **{field: None for field in fields}, missing_reason='Benchmark by_request.csv was not recorded'))
            continue
        with _safe(evaluation_root, relative).open(newline='', encoding='utf-8') as stream:
            raw = list(csv.DictReader(stream))
        require(len(raw) == len(identities) and {r['request_id'] for r in raw} == set(identities),
                'CPU replay benchmark request inventory changed')
        values = []
        for row in raw:
            rid = row['request_id']
            require(row['category'] == identities[rid]['category'] and row.get('arm', arm) == arm,
                    'CPU replay benchmark identity changed')
            require(_number(row['decode_steps'], integer=True) == identities[rid]['n_decode']
                    and _number(row['rounds'], integer=True) == 3, 'CPU replay round/decode coverage changed')
            values.append(dict(category=row['category'], **{field: _number(row.get(field)) for field in fields}))
        aggregated = {field: balanced_mean(values, field, categories) for field in fields}
        rows.append(dict(arm=arm, scope='all_real_decode', requests_total=len(raw), **aggregated,
            weighting='3 rounds averaged within request, then requests within category, then8 categories equal',
            quantile_interpretation='p50/p95 columns are means of per-request p50/p95, not pooled quantiles',
            timing_scope='CPU offline replay; no model decode, D2H, H2D or prefetch benefit measurement',
            missing_reason=None if all(value is not None for value in aggregated.values())
                else 'A benchmark field is missing or a required category has no valid events'))
    return rows


def _memory_table(storage, setup=None):
    rows = []
    shared = storage.get('shared_unique_storage', {})
    rows.append(dict(stage='shared', arm='all', unique_payload_bytes=shared.get('unique_bytes'),
        missing_reason=None if shared.get('unique_bytes') is not None else 'Unique shared storage inventory unavailable'))
    for stage in ('accuracy', 'after_benchmark'):
        for arm in ARMS:
            value = storage.get(stage, {}).get(arm, {})
            state, inventory, memory = value.get('state', {}), value.get('unique_storage', {}), value.get('memory', {})
            require(state.get('fine_records') is None or 0 <= state['fine_records'] <= 64,
                    'Recorded fine state exceeds its64-record bound')
            required_state = ('borrowed_coarse_payload_bytes', 'fine_preallocated_payload_bytes',
                'fine_occupied_payload_bytes', 'score_workspace_bytes', 'metadata_array_bytes',
                'metadata_python_bytes', 'fine_records', 'fine_capacity')
            missing = [name for name in required_state if state.get(name) is None]
            missing += ['unique_payload_bytes'] if inventory.get('unique_bytes') is None else []
            missing += [name for name in ('rss_bytes', 'pss_bytes') if memory.get(name) is None]
            rows.append(dict(stage=stage, arm=arm, unique_payload_bytes=inventory.get('unique_bytes'),
                **{name: state.get(name) for name in ('borrowed_coarse_payload_bytes',
                    'fine_preallocated_payload_bytes', 'fine_occupied_payload_bytes', 'score_workspace_bytes',
                    'metadata_array_bytes', 'metadata_python_bytes', 'fine_records', 'fine_capacity')},
                rss_bytes=memory.get('rss_bytes'), pss_bytes=memory.get('pss_bytes'),
                missing_fields=','.join(missing),
                missing_reason=None if not missing else 'Some storage/state/process fields were not recorded'))
    setup = setup or {}
    before = setup.get('memory_before', {})
    for stage in ('memory_before', 'memory_after_setup', 'memory_after_accuracy', 'memory_after_benchmark'):
        value = setup.get(stage, {})
        rows.append(dict(stage=stage, arm='whole_process', rss_bytes=value.get('rss_bytes'),
            pss_bytes=value.get('pss_bytes'), peak_rss_bytes=value.get('peak_rss_bytes'),
            rss_delta_from_before_bytes=None if value.get('rss_bytes') is None or before.get('rss_bytes') is None
                else value['rss_bytes']-before['rss_bytes'],
            pss_delta_from_before_bytes=None if value.get('pss_bytes') is None or before.get('pss_bytes') is None
                else value['pss_bytes']-before['pss_bytes'],
            memory_scope='Whole CPU process with both arms; these deltas do not isolate FIFO causal cost',
            missing_reason=None if value.get('rss_bytes') is not None and value.get('pss_bytes') is not None
                else 'RSS/PSS process checkpoint not fully recorded'))
    return rows


def _text(summary, categories, layer_rows, paired, capture, review, cpu, memory, setup):
    by = {(r['scope'], r['arm']): r for r in summary}
    differences = {(r['scope'], r['category'], r['metric']): r for r in paired}
    lines = [
        '本轮只评估固定 DeepSeek-V2-Lite 的单层提前 Top6：纯粗库与粗库＋FIFO64。',
        '粗库由既有800个建库请求选取1024条BF16记录；新80题来自8类各10题，经输入人工审核后冻结，'
        '没有用于粗库/FIFO容量选择或本轮校准。FIFO每条完整回放流从空库开始，仅在真实Token全部层完成后发布，'
        '跨请求因果保留，容量上限64。',
        f"实际采集{capture['requests']}题，共{capture['decode_steps']}次真实单Token decode；"
        f"零decode {capture['zero_decode_requests']}题，仅1步 {capture['single_decode_requests']}题，"
        f"少于64步 {capture['short_trace_requests']}题，EOS结束 {capture['eos_requests']}题。"
        f"输入审核累计拒绝并替补{len(review.get('rejected', {}))}题。",
        '准确率范围为目标物理层2..26。main仅decode步>=1，first_decode仅步0；'
        '先在请求内平均各层，再在类别内平均请求，最后8类等权。空轨迹保留身份但指标为空，不填0。', '']
    for scope in SCOPES:
        a, b = by[scope, ARMS[0]], by[scope, ARMS[1]]
        lines.append(f"{scope}：有效请求{a['valid_requests']}/{a['requests_total']}；"
            f"纯粗库 Recall@6 {_percent(a['recall_at_6'])}、完整Top6集合命中 {_percent(a['exact_match'])}；"
            f"FIFO64 Recall@6 {_percent(b['recall_at_6'])}、集合命中 {_percent(b['exact_match'])}。")
        for metric in METRICS:
            lines.append('FIFO−粗库 '+metric+'：'+_paired_text(differences[scope, 'all', metric])+'。')
    lines.extend(['', '重点层（各请求内统计后，类别与请求等权）：'])
    for scope in SCOPES:
        for layer in (2, 12, 25):
            own = {r['arm']: r for r in layer_rows if r['scope'] == scope and r['target_layer'] == layer}
            lines.append(f"{scope} L{layer}：Recall@6 "
                f"{_percent(own[ARMS[0]]['recall_at_6'])} → {_percent(own[ARMS[1]]['recall_at_6'])}；"
                f"集合命中 {_percent(own[ARMS[0]]['exact_match'])} → {_percent(own[ARMS[1]]['exact_match'])}。")
    lines.extend(['', '各类别差值及95%区间见 coarse_fifo_paired.csv。区间采用2000次整请求、类别内配对bootstrap，seed17；'
        '两组使用同一请求抽样。由于FIFO沿固定流继承历史，这些区间只描述该固定流的请求差异，'
        '不覆盖重新排列历史所产生的变化。', '',
        'CPU耗时是已有原生张量上的离线回放，不是GPU模型decode开销，也不能据此声称预取收益。'
        '执行顺序固定为先纯粗库的三轮，再FIFO64的三轮；未随机交错，可能受运行顺序影响。'])
    for row in cpu:
        def number(name): return '缺失' if row.get(name) is None else f"{row[name]:.3f}"
        lines.append(f"{row['arm']}：CPU可用ID平均等待 {number('cpu_ready_mean_us')} 微秒/预测，"
            f"回放Token平均 {number('token_wall_mean_ms')} 毫秒，请求平均 {number('predictor_request_wall_ms')} 毫秒。")
    shared = next((r for r in memory if r['stage'] == 'shared'), {})
    lines.extend(['', '内存：共享底层NumPy/Torch存储去重后为 '
        +('缺失（未记录）' if shared.get('unique_payload_bytes') is None else str(shared['unique_payload_bytes'])+' 字节')
        +'。借用粗库不重复相加；细库预分配、占用、工作区、Python元数据和进程RSS/PSS分别见 memory.csv。'
        '存储字节不等于进程总内存。'])
    increment = next((r for r in memory if r['stage'] == 'memory_after_setup'), {})
    if increment.get('rss_delta_from_before_bytes') is not None:
        lines.append(f"两组均加载后，相对加载前的进程RSS增量为{increment['rss_delta_from_before_bytes']}字节；"
            '这是整进程检查点差值，不能单独归因给FIFO。')
    if not setup:
        lines.append('CPU setup记录缺失；未推算初始化成本或CPU内存增量。')
    lines.append('GPU阶段仅完成真实轨迹采集；其hook墙钟属于采集成本，本报告不把它当作无hook模型推理延迟。')
    return '\n'.join(lines)+'\n'


def report(experiment):
    """Build bounded report artifacts exclusively from accepted saved results."""
    root = Path(experiment.ROOT); out = root/'report'; cfg = experiment.config()
    categories = tuple(experiment.CATEGORIES)
    require(len(categories) == len(set(categories)) == 8, 'Exactly eight fixed categories required')
    sources = {}
    def source(path):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), 'Missing accepted report source: '+str(path))
        sources[str(path)] = sha_file(path)
        return read_json(path)
    evaluation_root = root/'evaluation'
    complete = source(evaluation_root/'complete.json')
    collection = source(root/'collection/complete.json')
    review = source(root/'inputs/review_complete.json')
    require(complete.get('passed') is True and collection.get('passed') is True
            and collection.get('actual_cuda') is True and tuple(complete.get('arms', ())) == ARMS,
            'Both accepted CPU arms and actual native collection are required')
    binding = complete['binding']
    require(complete['identity'] == digest(binding) and binding.get('config_identity') == cfg['identity']
            and binding.get('capture_identity') == collection['identity']
            and binding.get('collection_manifest_sha256') == sources[str(root/'collection/complete.json')],
            'Evaluation/collection/config identities disagree')
    require(review.get('finalized') is True and review.get('all_current_inputs_accepted') is True,
            'Final input-only review is missing')
    inputs_path = root/'inputs/evaluation.jsonl'
    sources[str(inputs_path)] = sha_file(inputs_path)
    require(binding.get('inputs_sha256') == sources[str(inputs_path)]
            and binding.get('review_sha256') == sources[str(root/'inputs/review_complete.json')],
            'Evaluated input/review SHA changed')
    with inputs_path.open(encoding='utf-8') as stream:
        inputs = [json.loads(line) for line in stream if line.strip()]
    require(len(inputs) == len({r['id'] for r in inputs}) == 80
            and Counter(r['category'] for r in inputs) == Counter({c: 10 for c in categories}),
            'Report input identity/quota changed')
    require([r['id'] for r in inputs] == review['selected_ids'], 'Reviewed request order changed')
    inputs_by_id = {r['id']: r for r in inputs}
    identities = {}
    capture = dict(requests=0, decode_steps=0, zero_decode_requests=0,
        single_decode_requests=0, short_trace_requests=0, eos_requests=0)
    for item in collection['requests']:
        rid = item['id']; require(rid in inputs_by_id and rid not in identities, 'Unknown/repeated collection request')
        metadata_path = Path(item['metadata_path'])
        require(metadata_path.resolve().is_relative_to((root/'collection').resolve())
                and sha_file(metadata_path) == item['metadata_sha256'], 'Native metadata SHA/path changed')
        metadata = source(metadata_path); n = metadata['n_decode']; own = inputs_by_id[rid]
        require(metadata.get('passed') is True and metadata.get('identity') == collection['identity']
                and metadata.get('actual_cuda') is True and metadata.get('id') == rid
                and metadata.get('category') == own['category'] and metadata.get('input_ids') == own['input_ids']
                and type(n) is int and 0 <= n <= 64 and n == item['n_decode'],
                'Native request identity/count changed')
        identities[rid] = dict(category=own['category'], n_decode=n)
        capture['requests'] += 1; capture['decode_steps'] += n
        capture['zero_decode_requests'] += n == 0
        capture['single_decode_requests'] += n == 1
        capture['short_trace_requests'] += n < 64
        capture['eos_requests'] += metadata.get('stop_reason') == 'eos'
    require(set(identities) == set(inputs_by_id) and capture['requests'] == collection['request_count'] == 80
            and capture['decode_steps'] == collection['n_decode_total'], 'Native collection inventory changed')
    for relative, wanted in complete['outputs'].items():
        path = _safe(evaluation_root, relative)
        require(path.is_file() and sha_file(path) == wanted, 'Evaluation output SHA changed: '+relative)
        sources[str(path)] = wanted
    requests, layers = {}, {}
    for arm in ARMS:
        for name in ('by_request.csv', 'by_request_layer.csv'):
            require('accuracy/'+arm+'/'+name in complete['outputs'], 'Accuracy output not bound to evaluation receipt')
        requests[arm] = _read_accuracy(evaluation_root/'accuracy'/arm/'by_request.csv',
            layer=False, categories=categories, identities=identities)
        layers[arm] = _read_accuracy(evaluation_root/'accuracy'/arm/'by_request_layer.csv',
            layer=True, categories=categories, identities=identities)
        _check_request_layer_means(requests[arm], layers[arm])
    summary, by_category, by_layer, paired = accuracy_tables(requests, layers, categories)
    setup_path, storage_path = evaluation_root/'setup.json', evaluation_root/'storage.json'
    setup = source(setup_path) if setup_path.is_file() else {}
    storage = source(storage_path) if storage_path.is_file() else {}
    if setup:
        require(setup.get('passed') is True and setup.get('identity') == complete['identity']
                and tuple(setup.get('arm_order', ())) == ARMS, 'CPU setup/arm order changed')
    if storage:
        require(storage.get('passed') is True and storage.get('identity') == complete['identity'], 'Storage identity changed')
    cpu = _cpu_table(evaluation_root, complete, categories, identities)
    memory = _memory_table(storage, setup)
    outputs = {'summary.csv': _csv_bytes(summary), 'accuracy_by_category.csv': _csv_bytes(by_category),
        'accuracy_by_layer.csv': _csv_bytes(by_layer), 'coarse_fifo_paired.csv': _csv_bytes(paired),
        'cpu_replay.csv': _csv_bytes(cpu), 'memory.csv': _csv_bytes(memory),
        'RESULTS.txt': _text(summary, categories, by_layer, paired, capture, review, cpu, memory, setup).encode('utf-8')}
    for name, payload in outputs.items(): _write_once(out/name, payload, experiment.budget)
    require(all(sha_file(path) == wanted for path, wanted in sources.items()), 'Report input changed during read')
    result = dict(passed=True, identity=cfg['identity'], evaluation_identity=complete['identity'],
        collection_identity=collection['identity'], actual_saved_results_only=True,
        capture=capture, bootstrap=dict(repetitions=REPETITIONS, seed=SEED, unit='paired complete request',
            stratification='8 fixed categories; equal categories/equal requests within category'),
        source_sha256=sha_file(__file__), input_files=sources,
        outputs={name: hashlib.sha256(payload).hexdigest() for name, payload in outputs.items()},
        actual_model_decode_overhead_measured=False, prefetch_benefit_measured=False)
    _write_once(out/'complete.json', (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode(), experiment.budget)
    return result
