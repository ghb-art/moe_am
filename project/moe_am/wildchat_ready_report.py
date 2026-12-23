"""CPU-only summary of the isolated eight-request readiness comparison."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import io
import json
import math
import random
import statistics

from .common import atomic_json, now, read_json, sha_file

ARMS = ('demand', 'reference', 'optimized')


def require(ok, message):
    if not ok: raise ValueError(message)


def number(value):
    if value is None or value == '': return None
    require(not isinstance(value, bool), 'A statistic cannot be a boolean')
    value = float(value); require(math.isfinite(value), 'Nonfinite statistic')
    return value


def integer(value):
    require(not isinstance(value, bool), 'An integer cannot be a boolean')
    return int(value)


def boolean(value):
    require(value in (True, False, 'True', 'False', 'true', 'false'), 'Expected an explicit boolean')
    return value in (True, 'True', 'true')


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def quantile(values, p):
    values = sorted(value for value in values if value is not None)
    if not values: return None
    index = (len(values)-1)*p; lo = int(index); hi = min(lo+1, len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def csv_bytes(values):
    values = list(values); stream = io.StringIO(newline='')
    names = list(dict.fromkeys(key for row in values for key in row))
    writer = csv.DictWriter(stream, names); writer.writeheader(); writer.writerows(values)
    return stream.getvalue().encode('utf-8')


def paired(values, metric, baseline, *, seed=17, draws=2000):
    indexed = {(row['request_id'], row['arm']):row for row in values}
    ids = sorted(rid for rid, arm in indexed if arm == 'optimized'
                 and indexed[rid, arm].get(metric) is not None
                 and indexed[rid, baseline].get(metric) is not None)
    diffs = [indexed[rid, 'optimized'][metric]-indexed[rid, baseline][metric] for rid in ids]
    if not diffs:
        return dict(method='optimized', baseline=baseline, metric=metric, requests=0,
            delta=None, ci95_low=None, ci95_high=None, bootstrap_draws=draws, seed=seed,
            scope='No paired nonmissing observations; not replaced by zero')
    rng = random.Random(seed); boot = [mean([diffs[rng.randrange(len(diffs))]
                                            for _ in diffs]) for _ in range(draws)]
    return dict(method='optimized', baseline=baseline, metric=metric, requests=len(diffs),
        delta=mean(diffs), ci95_low=quantile(boot, .025), ci95_high=quantile(boot, .975),
        bootstrap_draws=draws, seed=seed,
        scope='Paired whole-request conditional bootstrap; eight distinct requests, one run each; no repeatability estimate')


def load_trials(root, phase, expected, ids):
    manifest = read_json(root/phase/'complete.json')
    require(manifest['passed'] and len(manifest['requests']) == expected, 'Incomplete '+phase)
    output = []; seen = set()
    for item in manifest['requests']:
        path = Path(item['metadata_path']).resolve()
        require(path.is_relative_to((root/phase).resolve()), 'Foreign request output')
        if item.get('metadata_sha256'): require(sha_file(path) == item['metadata_sha256'], 'Request metadata changed')
        meta = read_json(path); trial_path = Path(meta['trial_path'])
        require(meta['passed'] and meta['identity'] == manifest['identity']
                and trial_path.resolve().parent == path.parent and sha_file(trial_path) == meta['trial_sha256'],
                'Request submission identity changed')
        for name, wanted in meta['files'].items(): require(sha_file(path.parent/name) == wanted, 'Request file changed')
        trial = read_json(trial_path); key = trial['request_id'], trial['arm']
        require(key not in seen and key[0] in ids, 'Repeated or foreign request')
        seen.add(key); output.append((trial, path.parent))
    arms = ARMS if phase in ('smoke', 'timing') else ARMS[1:]
    require(seen == {(rid, arm) for rid in ids for arm in arms}, 'Incomplete paired request panel')
    return manifest, output


def performance(trials):
    request_rows = []; copy_rows = []
    for trial, folder in trials:
        row = {key:trial.get(key) for key in ('request_id', 'category', 'arm', 'decode_steps', 'request_ms',
            'decode_ms', 'decode_ms_per_token', 'prefill_ms', 'text_ready_ms', 'tail_drain_ms',
            'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes')}
        predictions = list(rows(folder/'predictions.csv.gz'))
        require(len(predictions) == (0 if row['arm'] == 'demand' else 25*row['decode_steps']), 'Prediction count differs')
        latencies = [(integer(x['cpu_result_ready_ns'])-integer(x['enqueued_ns']))/1e6 for x in predictions]
        queue = [integer(x['queue_wait_ns'])/1e6 for x in predictions if x.get('queue_wait_ns')]
        row.update(prediction_events=len(predictions), cpu_ready_ms_mean=mean(latencies),
            cpu_ready_ms_p50=quantile(latencies,.5), cpu_ready_ms_p95=quantile(latencies,.95),
            queue_ms_mean=mean(queue))
        copies = list(rows(folder/'copies.csv.gz'))
        for phase in ('prefill', 'decode'):
            for kind in ('demand', 'prefetch'):
                own = [x for x in copies if x['phase'] == phase and x['kind'] == kind]
                times = [number(x['gpu_stream_ms']) for x in own]
                copy_rows.append(dict(request_id=row['request_id'], category=row['category'], arm=row['arm'],
                    phase=phase, kind=kind, physical_copies=len(own),
                    physical_bytes=sum(integer(x['bytes']) for x in own),
                    copy_cuda_sum_ms=sum(times) if all(x is not None for x in times) else None,
                    copy_cuda_per_expert_mean_ms=mean(times), copy_cuda_per_expert_p50_ms=quantile(times,.5),
                    copy_cuda_per_expert_p95_ms=quantile(times,.95)))
                if phase == 'decode': row[kind+'_copies'] = len(own)
        row['total_copies'] = row['demand_copies']+row['prefetch_copies']; request_rows.append(row)
    summary = []
    metrics = ('request_ms','decode_ms_per_token','prefill_ms','text_ready_ms','tail_drain_ms',
               'cpu_ready_ms_mean','cpu_ready_ms_p50','cpu_ready_ms_p95','queue_ms_mean',
               'demand_copies','prefetch_copies','total_copies','gpu_allocated_bytes','gpu_reserved_bytes',
               'gpu_peak_allocated_bytes','gpu_peak_reserved_bytes')
    for arm in ARMS:
        own = [x for x in request_rows if x['arm'] == arm]
        summary.append(dict(arm=arm, requests=len(own), actual_decode_steps=sum(x['decode_steps'] for x in own),
            **{key:mean([x[key] for x in own]) for key in metrics},
            cpu_quantiles='Each request event quantile, then request-equal mean; no pooled fivefold samples'))
    copies_summary = []
    for arm in ARMS:
        for phase in ('prefill','decode'):
            for kind in ('demand','prefetch'):
                own = [x for x in copy_rows if (x['arm'],x['phase'],x['kind']) == (arm,phase,kind)]
                copies_summary.append(dict(arm=arm,phase=phase,kind=kind,requests=len(own),
                    physical_copies_total=sum(x['physical_copies'] for x in own),
                    physical_bytes_total=sum(x['physical_bytes'] for x in own),
                    **{key:mean([x[key] for x in own]) for key in ('physical_copies','physical_bytes',
                        'copy_cuda_sum_ms','copy_cuda_per_expert_mean_ms','copy_cuda_per_expert_p50_ms',
                        'copy_cuda_per_expert_p95_ms')}))
    return request_rows, summary, copy_rows, copies_summary


def readiness(trials):
    by_request = []; reasons = []
    for trial, folder in trials:
        checks = list(rows(folder/'readiness_checkpoints.csv.gz'))
        predictions = list(rows(folder/'readiness_predictions.csv.gz'))
        native = list(rows(folder/'readiness_native.csv.gz'))
        copies = list(rows(folder/'readiness_copies.csv.gz'))
        expected = {(step, layer) for step in range(trial['decode_steps']) for layer in range(2,27)}
        require(len(checks) == len(expected) and {(integer(x['step']),integer(x['layer'])) for x in checks} == expected,
                'Incomplete native-ID-before-demand readiness checks')
        require(len(predictions) == len(native) == len(checks)*6, 'Incomplete six-expert readiness coverage')
        for scope in ('all_targets','nonresident4_26'):
            for segment in ('all_decode','main_exclude_decode0'):
                legal = lambda x: (scope == 'all_targets' or integer(x['layer']) >= 4) and (
                    segment == 'all_decode' or integer(x['step']) >= 1)
                own = [x for x in checks if legal(x)]; n = len(own)
                real = [x for x in native if legal(x)]; pred = [x for x in predictions if legal(x)]
                by_request.append(dict(request_id=trial['request_id'], category=trial['category'], arm=trial['arm'],
                    scope=scope, segment=segment, layer_events=n,
                    predicted_all6_ready=sum(boolean(x['all_predicted_six_ready']) for x in own),
                    native_all6_ready=sum(boolean(x['all_native_six_ready']) for x in own),
                    predicted_all6_ready_rate=mean([int(boolean(x['all_predicted_six_ready'])) for x in own]),
                    native_all6_ready_rate=mean([int(boolean(x['all_native_six_ready'])) for x in own]),
                    prediction_present_rate=mean([int(boolean(x['prediction_present'])) for x in own]),
                    predicted_expert_ready_rate=mean([int(x['status']=='cached_ready') for x in pred]),
                    native_expert_ready_rate=mean([int(x['status']=='cached_ready') for x in real])))
        counts = Counter((x['status'],x['reason']) for x in copies)
        require(len(copies) == sum(1 for x in rows(folder/'copies.csv.gz') if x['kind'] == 'prefetch'),
                'Physical prefetch diagnostics coverage differs')
        reasons.extend(dict(request_id=trial['request_id'], category=trial['category'], arm=trial['arm'],
            status=status, reason=reason, physical_copies=count) for (status,reason),count in sorted(counts.items()))
    summary = []
    for arm in ARMS[1:]:
        for scope in ('all_targets','nonresident4_26'):
            for segment in ('all_decode','main_exclude_decode0'):
                own = [x for x in by_request if (x['arm'],x['scope'],x['segment']) == (arm,scope,segment)]
                summary.append(dict(arm=arm, scope=scope, segment=segment, requests=len(own),
                    layer_events=sum(x['layer_events'] for x in own),
                    **{key:mean([x[key] for x in own]) for key in ('predicted_all6_ready_rate','native_all6_ready_rate',
                        'prediction_present_rate','predicted_expert_ready_rate','native_expert_ready_rate')}))
    return by_request, summary, reasons


def report(experiment):
    root = Path(experiment.ROOT); cfg = experiment.config(); output = root/'report'; output.mkdir(exist_ok=True)
    done = output/'complete.json'
    if done.exists():
        old = read_json(done); require(old['passed'] and old['identity'] == cfg['identity'], 'Report identity changed')
        for name,wanted in old['outputs'].items(): require(sha_file(output/name) == wanted, 'Report changed')
        return old
    accuracy = read_json(root/'accuracy/complete.json')
    require(accuracy['passed'] and accuracy['requests'] == 80 and accuracy['events'] == 124175
            and accuracy['mismatches'] == 0, 'Full original eighty-request equivalence is required')
    ids = cfg['trial_ids']; require(len(ids) == len(set(ids)) == 8, 'Exactly eight fixed requests required')
    smoke, _ = load_trials(root,'smoke',6,cfg['smoke_ids'])
    timing, trials = load_trials(root,'timing',24,ids)
    diagnostic, diagnostic_trials = load_trials(root,'diagnose',16,ids)
    require(len(timing.get('warmups',[])) == 3, 'Three separately recorded warmups required')
    requests, summary, copies, copy_summary = performance(trials)
    ready_requests, ready_summary, reasons = readiness(diagnostic_trials)
    differences = [paired(requests, metric, baseline) for baseline in ('reference','demand')
                   for metric in ('request_ms','decode_ms_per_token')]
    selected = [x for x in ready_requests if x['scope']=='nonresident4_26' and x['segment']=='main_exclude_decode0']
    ready_differences = [paired(selected,metric,'reference') for metric in
                         ('predicted_all6_ready_rate','native_all6_ready_rate','native_expert_ready_rate')]
    by_arm = {x['arm']:x for x in summary}; fmt = lambda value: '未测' if value is None else f'{value:.3f}'
    text = ['DeepSeek WildChat：粗1024＋FIFO64就绪专项优化小试','',
        '八类交替各一题，共8个不同请求；每方法一轮。正式24次与16次独立就绪诊断分开，另6次8-decode smoke及3次预热。',
        '全部80题124175事件已逐事件验证候选、回退、BF16状态与Top6一致；调度排序取同次原Top-k的六个分数。',
        '第2项SubmittedBatchAdmission已在现有实际缓存MRO生效，本轮验证保留，不算新增收益。', '',
        '方法 | 完整请求ms | decode ms/Token | CPU-ready均值ms | demand复制/请求 | prefetch复制/请求']
    for arm in ARMS:
        x=by_arm[arm];text.append(' | '.join([arm]+[fmt(x[k]) for k in
            ('request_ms','decode_ms_per_token','cpu_ready_ms_mean','demand_copies','prefetch_copies')]))
    text += ['','optimized减对照（负时间差更快）；2000次整请求配对bootstrap，只描述本批单轮条件：']
    for x in differences: text.append(f"{x['baseline']} {x['metric']}: {fmt(x['delta'])}，95% [{fmt(x['ci95_low'])}, {fmt(x['ci95_high'])}]")
    text += ['','独立诊断主集：非全常驻物理4–26层，排除decode0。']
    for x in ready_summary:
        if x['scope']=='nonresident4_26' and x['segment']=='main_exclude_decode0':
            percent = lambda key: fmt(None if x[key] is None else 100*x[key])
            text.append(f"{x['arm']}: 预测六专家全ready {percent('predicted_all6_ready_rate')}%；真实六专家全ready {percent('native_all6_ready_rate')}%；真实专家逐项ready {percent('native_expert_ready_rate')}%")
    text += ['', '诊断仅在原生ID已到CPU、batch受保护、首次demand acquire前做非阻塞检查；是CPU观察区间，不是精确GPU Gate完成时刻。',
        '缺预测记nopred保留分母；复制四态不按是否被真实Top6选中过滤。全ready包含原缓存驻留，不能全部算作预取贡献。',
        '正式无就绪探针；诊断耗时不进入正式延迟。CPU-ready含队列/D2H/计算；复制CUDA区间不是主链路stall，各重叠分项不能相加。',
        '每方法8题单轮，区间不包含跨轮运行波动，不能声称稳定泛化或稳定加速。旧性能数字未用于本轮差值。',
        '平均P50/P95先每请求计算事件分位数，再请求等权；GPU内存是同worker当前资源记录，并非最低内存部署。',
        'accuracy/complete.json保存80题质量；policy.json保存实际排序/准入/经验窗口及回退计数。']
    artifacts = {'request_results.csv':csv_bytes(requests), 'summary.csv':csv_bytes(summary),
        'paired_differences.csv':csv_bytes(differences), 'copy_by_request.csv':csv_bytes(copies),
        'copy_summary.csv':csv_bytes(copy_summary), 'readiness_by_request.csv':csv_bytes(ready_requests),
        'readiness_summary.csv':csv_bytes(ready_summary), 'readiness_paired_differences.csv':csv_bytes(ready_differences),
        'copy_readiness_reasons.csv':csv_bytes(reasons), 'accuracy.json':(json.dumps(accuracy['quality'],ensure_ascii=False,indent=2)+'\n').encode(),
        'RESULTS.txt':('\n'.join(text)+'\n').encode()}
    for name,payload in artifacts.items():
        path=output/name
        if path.exists(): require(path.read_bytes()==payload,'Refuse to overwrite a different report')
        else: path.write_bytes(payload)
    result = dict(passed=True,identity=cfg['identity'],formal_requests=24,diagnostic_requests=16,
        distinct_requests=8,rounds=1,full_accuracy_events=124175,original_prediction_mismatches=0,
        inputs={phase:sha_file(root/phase/'complete.json') for phase in ('accuracy','smoke','timing','diagnose')},
        outputs={name:sha_file(output/name) for name in artifacts},at=now())
    atomic_json(done,result); return result
