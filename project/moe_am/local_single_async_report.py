"""Independent posthoc analysis of a completed single-stage async benchmark.

Run under the existing CPU guard with ``--job``.  The worker refuses to label
an incomplete experiment complete.  All input receipts and output CSVs are
SHA-bound, and profiling or reporting work is outside request timing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .five_core_prepare import TIMING_IDS
from .local_single_async_benchmark import LAYERS, METHODS, design
from .local_single_pipeline import budget, check_stage, validate_config, verify

METHOD_SET = set(METHODS)
STATUSES = ('on_time', 'late', 'uncertain', 'unmeasured')


def _number(value, name):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError('Missing numeric ' + name) from None
    if not math.isfinite(x):
        raise ValueError('Nonfinite numeric ' + name)
    return x


def _bool(value, name):
    if value in (True, 'True', 'true', '1'):
        return True
    if value in (False, 'False', 'false', '0'):
        return False
    raise ValueError('Invalid boolean ' + name)


def _optional(value, name):
    return None if value is None or value == '' else _number(value, name)


def percentile(values, q):
    if not values:
        return None
    data = sorted(values)
    x = (len(data)-1)*q
    lo = int(x); hi = min(lo+1, len(data)-1)
    return data[lo] + (data[hi]-data[lo])*(x-lo)


def paired_bootstrap(means, *, seed=17, iterations=2000):
    """Resample requests, never repeated rounds or event rows as units."""
    if len(means) < 2 or type(iterations) is not int or iterations < 1:
        raise ValueError('At least two paired requests and one bootstrap replicate are required')
    pairs = [(float(a), float(b)) for a, b in means]
    if any(not math.isfinite(a) or not math.isfinite(b) or b <= 0 for a, b in pairs):
        raise ValueError('Invalid paired request means')
    rng = random.Random(seed)
    n = len(pairs)
    ratios = []
    for _ in range(iterations):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        ratios.append(statistics.mean(x[0] for x in sample)/statistics.mean(x[1] for x in sample))
    ratio = statistics.mean(x[0] for x in pairs)/statistics.mean(x[1] for x in pairs)
    return {'ratio_of_request_means': ratio, 'ratio_ci95_low': percentile(ratios, .025),
            'ratio_ci95_high': percentile(ratios, .975),
            'paired_delta_ms': statistics.mean(a-b for a, b in pairs),
            'requests': n, 'bootstrap_repetitions': iterations, 'seed': seed,
            'at_most_5_percent_mean': ratio <= 1.05, 'at_most_20_percent_mean': ratio <= 1.20,
            'at_most_5_percent_ci_upper': percentile(ratios, .975) <= 1.05,
            'at_most_20_percent_ci_upper': percentile(ratios, .975) <= 1.20}


def _mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(values) if values else None


def summarize_events(trials):
    """Summarize by request/layer/round then give requests equal weight."""
    cells, per_request = {}, {}
    for trial in trials:
        rid, rnd = trial['request_id'], trial['round']
        for row in trial['events']:
            if row['decode_step'] == 0:
                continue
            key = (rid, row['target_layer'], rnd)
            cells.setdefault(key, []).append(row)
    groups = {}
    for (rid, layer, rnd), events in cells.items():
        cell = {'request_id': rid, 'target_layer': layer, 'round': rnd, 'events': len(events),
                'native_recall_at_6': statistics.mean(r['native_recall_at_6'] for r in events),
                'native_exact_match': statistics.mean(r['native_exact_match'] for r in events),
                'top6_mismatch_fraction': statistics.mean(not r['reference_top6_equal'] for r in events),
                'queue_wait_ms': statistics.mean(r['queue_wait_ms'] for r in events),
                'worker_wall_ms': statistics.mean(r['worker_wall_ms'] for r in events),
                'enqueue_to_ready_ms': statistics.mean(r['queue_wait_ms']+r['worker_wall_ms'] for r in events),
                'trigger_to_ready_low_ms': _mean(events, 'trigger_to_ready_low_ms'),
                'trigger_to_ready_high_ms': _mean(events, 'trigger_to_ready_high_ms')}
        for status in STATUSES:
            cell[status+'_fraction'] = statistics.mean(r['entry_classification'] == status for r in events)
        groups.setdefault((rid, layer), []).append(cell)
    metrics = ('native_recall_at_6', 'native_exact_match', 'top6_mismatch_fraction',
               'queue_wait_ms', 'worker_wall_ms', 'enqueue_to_ready_ms',
               'trigger_to_ready_low_ms', 'trigger_to_ready_high_ms') + tuple(s+'_fraction' for s in STATUSES)
    for (rid, layer), rounds in groups.items():
        per_request[(rid, layer)] = {'request_id': rid, 'target_layer': layer,
            'rounds': len(rounds), 'events': sum(x['events'] for x in rounds),
            **{m: _mean(rounds, m) for m in metrics}}
    layers = []
    for layer in sorted({layer for _, layer in per_request}):
        values = [v for (rid, l), v in per_request.items() if l == layer]
        flat = [e for trial in trials for e in trial['events']
                if e['decode_step'] > 0 and e['target_layer'] == layer]
        layers.append({'target_layer': layer, 'requests': len(values),
            'rounds': sum(x['rounds'] for x in values), 'events': len(flat),
            **{m: _mean(values, m) for m in metrics},
            'worker_wall_p50_ms_events_pooled': percentile([e['worker_wall_ms'] for e in flat], .50),
            'worker_wall_p95_ms_events_pooled': percentile([e['worker_wall_ms'] for e in flat], .95),
            'queue_wait_p95_ms_events_pooled': percentile([e['queue_wait_ms'] for e in flat], .95)})
    request_rows = []
    for rid in sorted({rid for rid, _ in per_request}):
        values = [v for (r, _), v in per_request.items() if r == rid]
        request_rows.append({'request_id': rid, 'layers': len(values),
            'events': sum(x['events'] for x in values), **{m: _mean(values, m) for m in metrics}})
    overall = {'requests': len(request_rows), 'layers': len(layers),
               'events': sum(x['events'] for x in request_rows),
               **{m: _mean(request_rows, m) for m in metrics},
               'weighting': 'within request/layer and round, then layer equal and request equal',
               'scope': 'excludes first decode; unmeasured and uncertain are not counted on time'}
    return layers, list(per_request.values()), request_rows, overall


def _csv(path, rows):
    path = Path(path); temp = path.with_name('.'+path.name+'.partial')
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def _load_events(path, trial):
    events, seen = [], set()
    with Path(path).open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            step, layer = int(row['decode_step']), int(row['target_layer'])
            key = step, layer
            if (row['request_id'] != trial['request_id'] or row['method'] != 'device_async'
                    or int(row['round']) != trial['round'] or key in seen
                    or layer not in LAYERS or not 0 <= step < trial['real_decode_forwards']
                    or row['scope'] != ('cold_start' if step == 0 else 'main')):
                raise ValueError('Async event identity, scope or coordinate differs')
            seen.add(key)
            status = row['entry_classification']
            if status not in STATUSES or (not trial['clock_calibrated'] and status != 'unmeasured'):
                raise ValueError('Invalid or uncalibrated deadline classification')
            ids = json.loads(row['predicted_ids'])
            if not isinstance(ids, list) or len(ids) != 6 or len(set(ids)) != 6:
                raise ValueError('Expected six CPU-delivered unique expert IDs')
            if _bool(row['candidate_and_fallback_audited'], 'candidate_and_fallback_audited'):
                raise ValueError('Main timings do not audit candidates or states')
            event = {'decode_step': step, 'target_layer': layer, 'entry_classification': status,
                     'reference_top6_equal': _bool(row['reference_top6_equal'], 'reference_top6_equal'),
                     'native_recall_at_6': _number(row['native_recall_at_6'], 'native_recall_at_6'),
                     'native_exact_match': _bool(row['native_exact_match'], 'native_exact_match'),
                     'queue_wait_ms': _number(row['queue_wait_ms'], 'queue_wait_ms'),
                     'worker_wall_ms': _number(row['worker_wall_ms'], 'worker_wall_ms'),
                     'trigger_to_ready_low_ms': _optional(row['trigger_to_ready_low_ms'], 'trigger_to_ready_low_ms'),
                     'trigger_to_ready_high_ms': _optional(row['trigger_to_ready_high_ms'], 'trigger_to_ready_high_ms')}
            if not 0 <= event['native_recall_at_6'] <= 1 or min(event['queue_wait_ms'], event['worker_wall_ms']) < 0:
                raise ValueError('Invalid prediction accuracy or CPU timing')
            events.append(event)
    expected = {(t, l) for t in range(trial['real_decode_forwards']) for l in LAYERS}
    if seen != expected:
        raise ValueError('Missing or extra target/decode event')
    return events


def _load_trials(root, identity, rounds, lease):
    base = root/'async_benchmark'
    expected = set(design(rounds))
    out = []
    for rid, method, rnd in sorted(expected):
        check_lease(lease)
        token = hashlib.sha256(json.dumps([rid, method, rnd], separators=(',', ':')).encode()).hexdigest()[:24]
        folder = base/'trials'/token
        marker = read_json(folder/'complete.json')
        expected_id = hashlib.sha256((identity+':async_benchmark:'+token).encode()).hexdigest()
        if (marker.get('passed') is not True or marker.get('identity') != expected_id
                or marker.get('request_id') != rid or marker.get('method') != method or marker.get('round') != rnd):
            raise ValueError('Async trial receipt differs')
        for name in ('request.json', 'events.csv', 'clock_audit.json'):
            if marker.get('outputs', {}).get(name) != sha_file(folder/name):
                raise ValueError('Async trial output SHA differs: '+name)
        trial = read_json(folder/'request.json')
        if (trial.get('request_id') != rid or trial.get('method') != method or trial.get('round') != rnd
                or trial.get('token_ids_equal') is not True or trial.get('stop_reason_equal') is not True
                or trial.get('consumer', trial.get('cpu_consumer')) not in ('cpu', 'CPU', True)
                or trial.get('diagnostic') is not False):
            raise ValueError('Async trial setup/output identity differs')
        n = trial.get('real_decode_forwards')
        if type(n) is not int or n < 0 or n != len(trial.get('generated_token_ids', []))-1:
            raise ValueError('Invalid real decode count')
        for key in ('request_wall_ms','post_model_drain_wall_ms'):
            if _number(trial.get(key), key) < 0:
                raise ValueError('Negative request timing')
        if method == 'pure_no_index':
            state = trial.get('history_transition_before_trial') or {}
            if (state.get('index_resident') is not False or state.get('no_index_live_reference_check') is not True
                    or state.get('allocated_bytes', 0) > state.get('model_only_initial_allocated_bytes', 0)+(32<<20)):
                raise ValueError('No-index pure trial still owns a prediction index')
        if method == 'device_async':
            trial['events'] = _load_events(folder/'events.csv', trial)
            quality = trial.get('reference_quality') or {}
            if (quality.get('events') != len(trial['events'])
                    or quality.get('mismatch_events_including_first') != sum(not r['reference_top6_equal'] for r in trial['events'])):
                raise ValueError('Per-trial prediction quality receipt differs')
        else:
            trial['events'] = []
        out.append(trial)
    if len(out) != len(expected):
        raise ValueError('Incomplete benchmark design')
    for rid in TIMING_IDS:
        group = [t for t in out if t['request_id'] == rid]
        if len({tuple(t['generated_token_ids']) for t in group}) != 1 or len({t['stop_reason'] for t in group}) != 1:
            raise ValueError('Real model outputs differ across comparison methods')
    return out


def _method_metrics(trials):
    metrics = []
    for method in METHODS:
        group = [r for r in trials if r['method'] == method]
        by_request = [statistics.mean(_number(r['request_wall_ms'], 'request_wall_ms') for r in group if r['request_id'] == rid)
                      for rid in TIMING_IDS]
        queue = [r.get('queue') or {} for r in group]
        values = [_number(r['post_model_drain_wall_ms'], 'post_model_drain_wall_ms') for r in group]
        rows = {'method': method, 'requests': len(TIMING_IDS), 'rounds': len(group)//len(TIMING_IDS),
                'request_wall_mean_ms': statistics.mean(by_request),
                'request_wall_p50_trial_ms': percentile([r['request_wall_ms'] for r in group], .50),
                'request_wall_p95_trial_ms': percentile([r['request_wall_ms'] for r in group], .95),
                'post_model_drain_mean_ms': statistics.mean(values),
                'post_model_drain_p95_trial_ms': percentile(values, .95),
                'gpu_allocated_before_mean_bytes': statistics.mean(r['gpu_allocated_before_bytes'] for r in group),
                'gpu_reserved_before_mean_bytes': statistics.mean(r['gpu_reserved_before_bytes'] for r in group),
                'gpu_peak_allocated_max_bytes': max(r['gpu_peak_allocated_bytes'] for r in group),
                'gpu_peak_reserved_max_bytes': max(r['gpu_peak_reserved_bytes'] for r in group),
                'rss_after_mean_bytes': statistics.mean(r['rss_after']['VmRSS'] for r in group),
                'queue_max_messages': max((q.get('max_messages', 0) for q in queue), default=0),
                'queue_max_accounting_bound_bytes': max((q.get('max_pending_and_retained_accounting_bound_bytes', 0) for q in queue), default=0)}
        metrics.append(rows)
    return metrics


def run(job):
    root = Path(job['output_dir']).resolve()
    if root.parent != Path('/opt/moe/data/results').resolve() or root.is_symlink():
        raise ValueError('Expected a dedicated result directory')
    lease = job.get('lease_path')
    if not lease:
        raise ValueError('Guard lease required')
    check_lease(lease)
    config_path = root/'run_config.json'
    config = read_json(config_path)
    configured_root, execution, _, _ = validate_config(config['config'])
    if configured_root.resolve() != root:
        raise ValueError('Frozen output directory differs')
    budget(8 << 20, execution=execution)
    verify(config, root)
    identity = config['identity']
    for stage in ('async_smoke', 'async_benchmark'):
        if not check_stage(root, stage, identity):
            raise ValueError('Incomplete experiment: missing completed '+stage)
    stage_receipt = root/'receipts/async_benchmark.json'
    stage = read_json(stage_receipt)
    definitions = [x for x in config['config']['stages'] if x['name'] == 'async_benchmark']
    if len(definitions) != 1:
        raise ValueError('Exactly one benchmark stage definition is required')
    rounds = definitions[0].get('rounds', config['config'].get('worker_options', {}).get('rounds', 3))
    expected_trials = len(design(rounds))
    if stage.get('trials') != expected_trials:
        raise ValueError('Completed benchmark does not contain the required full trial count')
    trials = _load_trials(root, identity, rounds, lease)
    async_trials = [r for r in trials if r['method'] == 'device_async']
    layers, request_layer, requests, overall = summarize_events(async_trials)
    if len(layers) != len(LAYERS) or len(requests) != len(TIMING_IDS):
        raise ValueError('Incomplete request/layer main-event coverage')
    if any(r['requests'] != len(TIMING_IDS) or r['rounds'] != rounds*len(TIMING_IDS) for r in layers):
        raise ValueError('Incomplete per-layer request/round coverage')
    method_metrics = _method_metrics(trials)
    timing_pairs = {}
    for numerator, denominator in [('device_async','pure_no_index'), ('device_async','pure_index'),
                                    ('pure_index','pure_no_index')]:
        pairs = []
        for rid in TIMING_IDS:
            a = statistics.mean(r['request_wall_ms'] for r in trials if r['request_id'] == rid and r['method'] == numerator)
            b = statistics.mean(r['request_wall_ms'] for r in trials if r['request_id'] == rid and r['method'] == denominator)
            pairs.append((a,b))
        timing_pairs[numerator+'_vs_'+denominator] = paired_bootstrap(pairs)
    report_dir = root/'posthoc_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    test = source.parent.parent/'tests/test_local_single_async_report.py'
    if not test.is_file():
        raise ValueError('Posthoc report contract test source is required')
    report_identity = {'schema': 'local-single-async-posthoc-v1', 'run_identity': identity,
        'run_config_sha256': sha_file(config_path), 'benchmark_receipt_sha256': sha_file(stage_receipt),
        'benchmark_stage_sha256': sha_file(root/'stages/async_benchmark.json'),
        'smoke_receipt_sha256': sha_file(root/'receipts/async_smoke.json'),
        'report_source_sha256': sha_file(source), 'report_test_sha256': sha_file(test),
        'seed': 17, 'paired_bootstrap_repetitions': 2000}
    config_out = report_dir/'report_config.json'
    if config_out.exists() and read_json(config_out) != report_identity:
        raise ValueError('Existing posthoc report identity differs')
    for file in (source, test):
        dst = report_dir/'source'/file.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and sha_file(dst) != sha_file(file):
            raise ValueError('Existing posthoc source snapshot differs')
        if not dst.exists(): shutil.copy2(file, dst)
    atomic_json(config_out, report_identity)
    outputs = [config_out, report_dir/'source'/source.name, report_dir/'source'/test.name]
    for name, rows in [('by_layer.csv', layers), ('by_request_layer.csv', request_layer),
                       ('by_request.csv', requests), ('method_timing_memory.csv', method_metrics)]:
        check_lease(lease); budget(1 << 20, execution=execution); _csv(report_dir/name, rows); outputs.append(report_dir/name)
    summary = {'passed': True, 'run_identity': identity, 'request_count': len(TIMING_IDS),
               'rounds': rounds, 'layers': list(LAYERS), 'event_summary': overall,
               'method_timing_memory': method_metrics, 'paired_timing': timing_pairs,
               'pure_no_index_scope': 'no GPU prediction index or separate GateBank; CPU trace history remains resident',
               'pure_index_scope': 'same GPU index and GateBank resident as predictor',
               'comparison_scope': 'same worker; fully drained requests; bootstrap over five paired requests',
               'uncertainty': 'Clock-uncertain and unmeasured events are separate from on-time; intervals are conditional on the five sampled requests and shared history.'}
    atomic_json(report_dir/'summary.json', summary); outputs.append(report_dir/'summary.json')
    effect = timing_pairs['device_async_vs_pure_no_index']
    lines = ['# 单次局部跨层异步对照', '',
             '该报告仅根据完整 SHA 绑定的实验收据生成；每层每请求等权，首个 decode 单列且不入主统计。', '',
             f"- 真实请求时延：异步 / 无GPU索引纯模型 = {effect['ratio_of_request_means']:.4f}，"
             f"五请求配对bootstrap 95%区间 [{effect['ratio_ci95_low']:.4f}, {effect['ratio_ci95_high']:.4f}]。",
             f"- 平均每层 Recall@6 {overall['native_recall_at_6']:.4%}；完整集合命中率 {overall['native_exact_match']:.4%}。",
             f"- 目标 Gate 入口前确定已就绪 {overall['on_time_fraction']:.4%}；确定逾期 {overall['late_fraction']:.4%}；"
             f"不确定 {overall['uncertain_fraction']:.4%}；未测 {overall['unmeasured_fraction']:.4%}。",
             '- 请求墙钟包括请求私有索引与工作线程创建，以及模型生成后的队列排空与预测流完成等待。',
             '- 无GPU索引纯模型仍驻留CPU历史轨迹；同索引驻留纯模型另列。预留显存未清空。',
             '- 正式每事件对照专家集合及原生Recall；候选身份与预测残差逐位核验仅在短smoke中进行。',
             '- 五个请求的bootstrap区间为条件描述，不证明跨任务或任意请求泛化；未实现专家预取。',
             '', '逐层、逐请求、队列、内存和配对结果见同目录CSV及summary.json。', '']
    (report_dir/'summary.md').write_text('\n'.join(lines), encoding='utf-8'); outputs.append(report_dir/'summary.md')
    check_lease(lease); budget(1 << 20, execution=execution)
    complete = {'passed': True, 'created_at': now(), 'identity': report_identity,
                'outputs': {str(p.relative_to(report_dir)): sha_file(p) for p in outputs}}
    atomic_json(report_dir/'complete.json', complete)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(read_json(args.job))
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
