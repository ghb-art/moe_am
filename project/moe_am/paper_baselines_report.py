"""Check and summarize the sealed WildChat1600 baseline results on CPU."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import struct

from . import paper_baselines1600 as control, paper1600_stream as stream
from . import paper1600_reference as reference, paper_wildchat_stats as stats
from .common import atomic_json, digest, read_json, sha_file
from .paper1600_report import _metric
from .paper_wildchat_events import unpack


SYSTEM = ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'decode_tokens_per_second',
          'text_ready_ms', 'tail_drain_ms', 'demand_copies', 'prefetch_copies',
          'decode_transfer_bytes', 'total_transfer_bytes', 'demand_transfer_sync_ms', 'demand_acquire_ms',
          'copy_stream_ms', 'prediction_core_ms_per_call', 'enqueue_ready_ms_per_call',
          'predictor_d2h_bytes', 'predictor_d2h_wait_ms', 'map_maintenance_ms',
          'demand_ready_at_acquire_rate', 'cpu_rss_bytes', 'cpu_pss_bytes',
          'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_sampled_peak_bytes',
          'pinned_expert_bytes')
METRICS = SYSTEM + tuple(scope + '_' + metric for scope in ('main', 'first')
                         for metric in ('recall', 'exact', 'missing'))
LAYER_FIELDS = ('predictions', 'demand_copies', 'prefetch_copies', 'copy_stream_ms',
                'demand_ready_at_acquire', 'demand_inflight_at_acquire',
                'demand_missing_at_acquire', 'demand_acquire_wall_ns',
                'demand_transfer_sync_wall_ns', 'prediction_core_ns', 'enqueue_to_ready_ns')
LABELS = {'demand':'按需加载', 'local':'局部联合检索', 'fate':'Fate', 'dali':'DALI',
          'finemoe':'FineMoE', 'moe_infinity':'MoE-Infinity',
          'speculating':'Speculating Experts'}
need = control.require


def _checked(path, sha, root):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
         and sha_file(path) == sha, f'Missing or modified sealed evidence: {path}')
    return path


def _mean(values):
    values = [x for x in values if x is not None]
    return statistics.fmean(values) if values else None


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _input_reference(dataset, cfg):
    path = _checked(dataset/'inputs/main.jsonl', cfg['input_sha256'], dataset)
    with path.open(encoding='utf8') as fh:
        rows = [json.loads(line) for line in fh]
    stats.require_full_cohort([dict(request_id=row['id'], category=row['category']) for row in rows])
    order = reference.order_sha256([row['id'] for row in rows])
    src = dataset/'accuracy/main'
    receipt = read_json(_checked(src/'complete.json', cfg['reference_sha256'], src))
    refs = []
    need(receipt['passed'] is True and receipt['request_count'] == len(rows)
         and receipt['order_sha256'] == order, 'Reference input order differs')
    for index, row in enumerate(rows):
        folder = reference.request_folder(src, row['id'], index, len(rows))
        m = read_json(_checked(folder/'metadata.json', receipt['request_metadata_sha256'][row['id']], src))
        need(all(row[key] == m[key] for key in ('id', 'category', 'document_group', 'input_ids')),
             'Reference request identity differs')
        data = _checked(folder/'local.pwc', m['local_pwc_sha256'], src).read_bytes()
        rid, category, events = unpack(data)
        steps = m['decode_steps']
        need((rid, category) == (row['id'], row['category']) and 0 <= steps <= 64
             and len(events) == 26 * steps and len(m['generated_token_ids']) == steps+1,
             'Reference layer/time coverage differs')
        native_blocks = [bytes(event['native_selected_experts']) for event in events]
        native_sha = hashlib.sha256(b''.join(struct.pack('<6q', *ids) for ids in native_blocks)).hexdigest()
        refs.append(dict(native_ids=b''.join(ids for j, ids in enumerate(native_blocks) if j % 26),
                         native_expert_sha256=native_sha, decode_steps=steps,
                         generated_token_ids=m['generated_token_ids'], stop_reason=m['stop_reason']))
    return rows, refs, order


def _quality(raw, truth, steps):
    need(len(raw) == len(truth) == steps*25*6, 'Prediction or reference payload length differs')
    groups = {name: [dict(count=0, intersect_sum=0, exact_sum=0, missing=0) for _ in range(25)]
              for name in ('first', 'main')}
    for offset in range(0, len(raw), 6):
        position = offset//6
        native = set(truth[offset:offset+6])
        saved = raw[offset:offset+6]
        prediction = set(saved) - {255}
        need(len(native) == 6 and len(prediction)+saved.count(255) == 6
             and all(expert < 64 for expert in prediction), 'Invalid expert set in prediction ledger')
        entry = groups['first' if position < 25 else 'main'][position % 25]
        entry['count'] += 1
        entry['intersect_sum'] += len(native & prediction)
        entry['exact_sum'] += prediction == native
        entry['missing'] += not prediction
    totals = {scope: {field: sum(v[field] for v in layers) for field in layers[0]}
              for scope, layers in groups.items()}
    totals['layers'] = {str(layer): {scope: groups[scope][layer-2] for scope in groups}
                        for layer in range(2, 27)}
    return totals, groups


def _quality_metrics(quality, scope):
    count = quality['count']
    return {scope+'_recall': _fraction(quality['intersect_sum'], count*6),
            scope+'_exact': _fraction(quality['exact_sum'], count),
            scope+'_missing': _fraction(quality['missing'], count)}


def _request(summary):
    row = {metric: _metric(summary, metric) for metric in SYSTEM}
    layer_values = list(summary['layers'].values())
    states = ('demand_ready_at_acquire', 'demand_inflight_at_acquire', 'demand_missing_at_acquire')
    counts = {name: sum(layer[name] for layer in layer_values) for name in states}
    row['demand_ready_at_acquire_rate'] = _fraction(counts[states[0]], sum(counts.values()))
    copies = None if row['demand_copies'] is None or row['prefetch_copies'] is None else (
        row['demand_copies']+row['prefetch_copies'])
    row['decode_transfer_bytes'] = None if copies is None else 17_301_504*copies
    total = summary.get('total_physical_copies')
    if total is not None:
        need(type(total) is int and total >= 0 and (copies is None or total >= copies),
             'Decode copies exceed all physical copies')
        row['total_transfer_bytes'] = 17_301_504*total
    transport = summary.get('predictor_transport') or {}
    row['predictor_d2h_bytes'] = transport.get('d2h_input_bytes')
    wait, update = transport.get('worker_d2h_wait_ns'), summary.get('map_maintenance_ns')
    row['predictor_d2h_wait_ms'] = None if wait is None else wait/1e6
    row['map_maintenance_ms'] = None if update is None else update/1e6
    need(all(val is None or (type(val) in (int, float) and math.isfinite(val) and val >= 0)
             for val in row.values()), 'Invalid request measurement')
    row.update(request_id=summary['request_id'], category=summary['category'],
               decode_steps=summary['decode_steps'])
    for scope in ('main', 'first'):
        quality = (summary['prediction_quality'] or {}).get(scope)
        row.update(_quality_metrics(quality or dict(count=0, intersect_sum=0, exact_sum=0, missing=0), scope))
        row[scope+'_events'] = quality['count'] if quality else 0
    return row


def _read_cell(root, cfg, mode, method, rows, refs, order):
    cell = control.cell(root, 'full', mode, method)
    complete = cell/'complete.json'
    stage_sha = sha_file(complete)
    owner = read_json(root/'owners'/f'full_{mode}_{method}.json')
    need(owner['proof'] == str(complete) and owner['sha256'] == stage_sha and owner['gpu'] is True,
         'Missing accepted GPU attempt')
    evidence = Path(owner['attempt'])
    for kind in ('terminal', 'release'):
        _checked(evidence/(kind+'.json'), owner[kind+'_sha256'], control.EXECUTION)
    done = read_json(complete)
    need(done['passed'] is True and done['stage'] == 'full' and done['policy'] == mode
         and done['arm'] == method and done['binding'] == digest(cfg)
         and done['completed'] == len(rows) and done['order_sha256'] == order,
         'Cell identity or cohort differs')
    result = read_json(_checked(cell/'stream_response.json', done['files']['stream_response.json'], cell))
    directory = Path(done['stream_path'])
    if not directory.is_absolute():
        directory = root/directory
    need(not directory.is_symlink() and directory.resolve().is_relative_to(root.resolve()),
         'Unexpected cell stream location')
    scfg = read_json(_checked(directory/'stream.json', done['stream_sha256'], directory))
    binding = scfg['binding']
    expected_arm = method if method in ('demand', 'local') else 'fate'
    need(scfg['schema'] == stream.SCHEMA and scfg['arm'] == expected_arm
         and scfg['request_count'] == result['completed'] == len(rows)
         and scfg['block_size'] == stream.BLOCK_SIZE and binding['method'] == method
         and binding['cache_mode'] == mode and binding['order_sha256'] == order
         and binding['config_sha256'] == sha_file(root/'config.json')
         and scfg['identity'] == result['identity'] == stream._identity(expected_arm, rows, binding),
         'Stream identity differs from the accepted cell')
    requests, layer_acc, pred_hashes = [], defaultdict(list), []
    ledger = {}
    for start in range(0, len(rows), stream.BLOCK_SIZE):
        block = stream._block_path(directory, start, len(rows))
        chunk = rows[start:start+stream.BLOCK_SIZE]
        ledger_name = block.name+'/commit.json'
        ledger[ledger_name] = sha_file(_checked(block/'commit.json', done['ledger'][ledger_name], directory))
        record = stream._read_completed(block, scfg['identity'], start, chunk)
        need(record is not None, 'Unsealed method/cache block')
        for i, row in enumerate(chunk, start):
            name = f'requests/{i:04d}'
            need(name+'/summary.json' in record['files'], 'Request summary not bound to its block')
            summary = read_json(block/name/'summary.json')
            ref = refs[i]
            need((summary['request_id'], summary['category'], summary['arm'], summary['cache_mode'])
                 == (row['id'], row['category'], method, mode)
                 and all(summary[key] == ref[key] for key in ('generated_token_ids', 'stop_reason',
                                                              'native_expert_sha256', 'decode_steps')),
                 'Native generation or route differs from the common reference')
            if mode == 'none' and ref['decode_steps']:
                need(summary['reuse_lifetime_checks']['ablation_decode_invalidations'] >= 156*ref['decode_steps'],
                     'Expert expiration coverage differs')
            layers = summary['layers']
            need(set(layers) <= {str(i) for i in stats.LAYERS}, 'Unknown physical layer in request summary')
            breakdown = None
            if method == 'demand':
                need(summary['prediction_quality'] is None and summary['prediction_sha256'] is None,
                     'On-demand row contains predictions')
            else:
                fname = name+'/predictions.bin.gz'
                need(fname in record['files'], 'Prediction payload not bound to its block')
                raw = gzip.decompress((block/fname).read_bytes())
                pred_sha = hashlib.sha256(raw).hexdigest()
                need(pred_sha == summary['prediction_sha256'], 'Forecast payload SHA differs')
                pred_hashes.append(pred_sha)
                expected, breakdown = _quality(raw, ref['native_ids'], ref['decode_steps'])
                need(expected == summary['prediction_quality'], 'Stored prediction quality differs from actual IDs')
            entry = _request(summary)
            entry.update(cache_mode=mode, method=method)
            requests.append(entry)
            for layer in stats.LAYERS:
                step_vals = layers.get(str(layer))
                values = {field: None if step_vals is None else step_vals[field] for field in LAYER_FIELDS}
                if breakdown and layer >= 2:
                    for scope in breakdown:
                        values.update(_quality_metrics(breakdown[scope][layer-2], scope))
                layer_acc[row['category'], layer].append(values)
    need(ledger == done['ledger'] and len(requests) == len(rows), 'Unmatched block in cell ledger')
    by_layer = []
    for (category, layer), items in layer_acc.items():
        by_layer.append(dict(cache_mode=mode, method=method, category=category, layer=layer,
                             requests=len(items), timed_requests=sum(r['copy_stream_ms'] is not None for r in items),
                             **{k: _mean(row.get(k) for row in items)
                                                      for k in LAYER_FIELDS + METRICS[-6:]}))
    setup_path = Path(result['attempt_setup_path'])
    setup = read_json(_checked(setup_path, result['attempt_setup_sha256'], directory))
    timings = {key: val for key, val in result.items() if key.endswith('_seconds') and
               (type(val) in (float, int) or val is None)}
    for section in ('maintenance_this_attempt_seconds', 'maintenance_previously_sealed_seconds'):
        timings.update({section+'_'+key: val for key, val in result.get(section, {}).items()})
    for key in ('model_load_seconds', 'history_setup_seconds', 'setup_seconds', 'allocator_limit_bytes',
                'cuda_sample_target_bytes'):
        timings[key] = setup.get(key)
    timings.update(cache_mode=mode, method=method)
    return requests, by_layer, pred_hashes, stage_sha, timings


def _equal_class(rows, metric):
    classes = [_mean(row[metric] for row in rows if row['category'] == category)
               for category in stats.CATEGORIES]
    return _mean(classes) if all(val is not None for val in classes) else None


def _paired(left, right, *, draws=2000, seed=17, block_size=40):
    need([(r['request_id'], r['category']) for r in left] ==
         [(r['request_id'], r['category']) for r in right], 'Paired request order differs')
    pairs = defaultdict(list)
    for a, b in zip(left, right):
        pairs[a['category']].append([None if a[k] is None or b[k] is None else b[k]-a[k]
                                     for k in METRICS])
    rng = random.Random(seed)
    lengths = [math.ceil(len(pairs[cat])/block_size) for cat in stats.CATEGORIES]
    samples = [[rng.choices(range(n), k=n) for n in lengths] for _ in range(draws)]
    out = []
    for j, key in enumerate(METRICS):
        sections = []
        for cat in stats.CATEGORIES:
            values = [row[j] for row in pairs[cat]]
            blocks = [[x for x in values[i:i+block_size] if x is not None]
                      for i in range(0, len(values), block_size)]
            sections.append([(sum(block), len(block)) for block in blocks])
        if not all(any(n for _, n in section) for section in sections):
            continue
        def measure(draw):
            ratios = []
            for section, indices in zip(sections, draw):
                group = [section[index] for index in indices]
                n = sum(n for _, n in group)
                if n == 0:
                    return None
                ratios.append(sum(s for s, _ in group)/n)
            return statistics.fmean(ratios)
        point = measure([range(n) for n in lengths])
        dist = [v for sample in samples if (v := measure(sample)) is not None]
        out.append(dict(metric=key, difference=point, valid_draws=len(dist),
                        ci_low=stats._percentile(dist, .025) if dist else None,
                        ci_high=stats._percentile(dist, .975) if dist else None))
    return out


def _csv(path, rows):
    need(bool(rows), 'Empty result table')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream_out = io.StringIO(newline='')
    writer = csv.DictWriter(stream_out, fields)
    writer.writeheader()
    writer.writerows(rows)
    blob = stream_out.getvalue().encode()
    if path.suffix == '.gz':
        blob = gzip.compress(blob, compresslevel=4, mtime=0)
    control.budget(len(blob)+(1<<16))
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(blob)
    tmp.replace(path)
    return sha_file(path)


def report(root=control.ROOT):
    from .paper1600_system_worker import ROOT as dataset
    cfg_path = root/'config.json'
    cfg = read_json(cfg_path)
    need(cfg['schema'] == 'paper-baselines1600-v1' and cfg['sources'] == control.manifest(),
         'Frozen report sources differ')
    rows, refs, order = _input_reference(dataset, cfg)
    cells, layers, receipt_hashes, forecast_hashes, stream_times = {}, [], {}, {}, []
    for mode in control.MODES:
        for method in control.METHODS:
            panel, layer, pred, receipt_sha, timings = _read_cell(root, cfg, mode, method, rows, refs, order)
            cells[mode, method] = panel
            layers.extend(layer)
            receipt_hashes[mode+'/'+method] = receipt_sha
            forecast_hashes[mode, method] = pred
            stream_times.append(timings)
    matched_forecasts = {method: sum(a == b for a,b in zip(forecast_hashes['none', method],
                                                          forecast_hashes['arc', method]))
                         for method in control.METHODS if method != 'demand'}
    summary, by_class, paired = [], [], []
    for (mode, method), data in cells.items():
        summary.append(dict(cache_mode=mode, method=method, requests=len(data),
                            decode_steps=sum(r['decode_steps'] for r in data),
                            main_events=sum(r['main_events'] for r in data),
                            first_events=sum(r['first_events'] for r in data),
                            **{key: _equal_class(data, key) for key in METRICS}))
        for cat in stats.CATEGORIES:
            part = [r for r in data if r['category'] == cat]
            by_class.append(dict(cache_mode=mode, method=method, category=cat, requests=len(part),
                                 **{k: _mean(r[k] for r in part) for k in METRICS}))
        if method != 'demand':
            comparisons = [(mode, 'demand')]
            if method != 'local':
                comparisons.append((mode, 'local'))
        else:
            comparisons = []
        if mode == 'arc':
            comparisons.append(('none', method))
        for baseline in comparisons:
            for entry in _paired(cells[baseline], data):
                paired.append(dict(baseline_cache=baseline[0], baseline_method=baseline[1],
                                   cache_mode=mode, method=method, block_size=40, draws=2000,
                                   seed=17, **entry))
    output = root/'report'
    output.mkdir(exist_ok=True)
    files = {}
    for name, data in {
        'summary.csv':summary, 'by_category.csv':by_class, 'by_layer.csv':layers,
        'by_request.csv.gz':[row for cell in cells.values() for row in cell], 'paired.csv':paired,
        'stream_timings.csv':stream_times,
    }.items():
        files[name] = _csv(output/name, data)
    def shown(value, scale=1):
        return '—' if value is None else f'{value*scale:.3f}'
    lines = ['# WildChat 1600 题统一方法及缓存对照', '',
             f'七种方法各跑两轮，合计 {sum(len(c) for c in cells.values()):,} 次有效请求。'
             '所有生成 ID、自然停止及真实路由顺序均与封存参考一致。', '',
             '| GPU 权重缓存 | 方法 | Recall@6 % | 完整 Top‑6 % | 预测核心 ms/次 | 请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for item in summary:
        metrics = [shown(item[key], factor) for key, factor in (
            ('main_recall',100), ('main_exact',100), ('prediction_core_ms_per_call',1),
            ('request_ms',1), ('decode_ms_per_token',1), ('demand_copies',1), ('prefetch_copies',1))]
        lines.append('| '+' | '.join([item['cache_mode'], LABELS[item['method']], *metrics])+' |')
    lines.extend(['', 'Recall 的主口径覆盖物理层 2–26，排除首个 decode。缺失预测按空集合计。'
                  '表中的耗时按请求、类别等权，真实发起的复制按 decode 计。首步、每类及逐层详情见 CSV。', '',
                  '缓存两轮逐请求预测集合序列完全相同的请求数为 '+'、'.join(
                      f'{LABELS[method]} {count}/1600' for method, count in matched_forecasts.items())+'。'
                  '配对差值在固定请求流上进行类内 40 题块重采样，2,000 次，种子 17。', '',
                  '`none` 保留当层计算与预取的临时槽。`arc` 使用 Fate 层内替换原理和共同布局。'
                  '概率图、激活矩阵、固定校准和局部粗细历史按各自规则建取。', '',
                  '获取专家时的就绪率按实际获取时点统计，包含原有常驻权重。'
                  '统一 Gate 前就绪和无用预取生命周期未测。复制流事件耗时不等于纯 PCIe DMA，'
                  '获取墙钟也包含调度。完整论文系统与统一适配的区别见项目 `docs/paper_baselines1600.md`。', ''])
    markdown = output/'summary.md'
    tmp = markdown.with_suffix('.md.partial')
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(markdown)
    files[markdown.name] = sha_file(markdown)
    atomic_json(output/'complete.json', dict(passed=True, schema='paper-baselines1600-report-v1',
        config_sha256=sha_file(cfg_path), input_sha256=cfg['input_sha256'], order_sha256=order,
        cells=receipt_hashes, files=files, identical_forecast_requests=matched_forecasts))


if __name__ == '__main__':
    report()
