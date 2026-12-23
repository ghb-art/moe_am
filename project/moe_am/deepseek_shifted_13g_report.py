"""Pair all eighty requests and summarize the observed layer/transfer sequence."""

from collections import Counter, defaultdict
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_shifted_timeline import FIELDS, MISSING, unpack
from .grouped_budget_compare import interval, verify_native


METRICS = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_ms',
           'decode_demand_copies', 'decode_prefetch_copies')


def rates(rows, layers):
    chosen = [r for r in rows if not r['first'] and r['layer'] in layers]
    if not chosen:
        return None, None
    return (100 * fmean(x['hits'] / (6 * x['events']) for x in chosen),
            100 * fmean(x['exact'] / x['events'] for x in chosen))


def write(root, config, labels):
    proof = read_json(root/'measurement.json')
    ids = config['ids']
    methods = config['methods']
    if (proof['binding'] != digest(config) or not proof['passed'] or proof['requests'] != 240
            or not 0 < proof['peak_sample_bytes'] <= config['gpu_sample_bytes']):
        raise ValueError('Incomplete protected 80-request comparison')
    checked_outputs(root, proof['files'])

    requests, first_example = [], []
    by_layer = defaultdict(Counter)
    accuracy = []
    for n, rid in enumerate(ids):
        current = [read_json(root/'timing/0'/arm/f'{n:03d}.json') for arm in methods]
        if any(r['id'] != rid or r['method'] != arm for r, arm in zip(current, methods, strict=True)):
            raise ValueError('Formal request or method order changed')
        for row in current:
            verify_native(row, current[0])
            arm, steps = row['method'], row['decode_steps']
            scores = row.get('layers', [])
            shared_recall, shared_exact = rates(scores, range(2, 27))
            all_recall, all_exact = rates(scores, range(1, 27))
            first_recall, first_exact = rates(scores, (1,))
            requests.append(dict(method=arm, id=rid, category=row['category'], decode_steps=steps,
                                 **{k: row[k] for k in METRICS}, recall_2_26=shared_recall,
                                 exact_2_26=shared_exact, recall_all_targets=all_recall,
                                 exact_all_targets=all_exact, recall_layer1=first_recall,
                                 exact_layer1=first_exact))
            accuracy.extend(dict(method=arm, id=rid, **x) for x in scores)
            if n == 0:
                first_example.extend(dict(method=arm,id=rid, **dict(zip(FIELDS['layers'], points, strict=True)))
                                     for points in unpack('layers', row['timeline']['layers']))
            counted = Counter()
            for points in unpack('layers', row['timeline']['layers']):
                sample = dict(zip(FIELDS['layers'], points, strict=True))
                step, layer, token = points[:3]
                counted[layer] += 1
                stats = by_layer[(arm, layer)]
                stats['events'] += 1
                for field in FIELDS['layers'][3:14]:
                    if not field.endswith('_gpu_us') or sample[field] == MISSING:
                        continue
                    stats[field] += sample[field] - token
                    stats[field + '_count'] += 1
                stats['layer_duration_us'] += sample['exit_gpu_us'] - sample['enter_gpu_us']
                stats['explicit_wait_us'] += sample['explicit_wait_us']
                stats['demand_copies'] += sample['demand_copies']
            if counted != {layer: steps for layer in range(27)}:
                raise ValueError('Incorrect per-layer timeline coverage in the sealed receipt')

    summary = {}
    stats_fields = (*METRICS, 'recall_2_26', 'exact_2_26', 'recall_all_targets', 'exact_all_targets',
                    'recall_layer1', 'exact_layer1')
    for arm in methods:
        selected = [r for r in requests if r['method'] == arm]
        summary[arm] = dict((field, fmean(data) if (data := [r[field] for r in selected if r[field] is not None])
                             else None) for field in stats_fields)
    paired = {}
    by_id = {(r['method'], r['id']): r for r in requests}
    for base in ('demand', 'group_heads'):
        paired[base] = {}
        for field in ('decode_ms_per_token', 'request_ms', 'recall_2_26', 'exact_2_26'):
            differences = []
            for rid in ids:
                one, two = by_id['shifted', rid], by_id[base, rid]
                if one[field] is not None and two[field] is not None:
                    differences.append((one['category'], one[field] - two[field]))
            paired[base][field] = interval(differences)

    averaged = []
    device_fields = [field for field in FIELDS['layers'][3:14] if field.endswith('_gpu_us')]
    for (arm, layer), stats in by_layer.items():
        counts = {field: stats[field + '_count'] for field in device_fields}
        averaged.append(dict(method=arm, layer=layer, events=stats['events'],
            **{'mean_' + field.removesuffix('_gpu_us') + '_from_token_start_us':
               stats[field] / counts[field] if counts[field] else None for field in device_fields},
            observed_required_copy_events=counts['last_required_copy_end_gpu_us'],
            **{'mean_' + field: stats[field] / stats['events'] for field in
               ('layer_duration_us', 'explicit_wait_us', 'demand_copies')}))

    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'by_request.csv', requests)
    write_csv(out/'accuracy_by_layer_and_request.csv', accuracy)
    write_csv(out/'timeline_by_layer.csv', averaged)
    write_csv(out/'first_request_timeline.csv', first_example)
    atomic_json(out/'summary.json', dict(metrics=summary, shifted_minus=paired,
                requests=proof['requests'], seconds=proof['seconds'], gpu_sample_bytes=proof['peak_sample_bytes']))

    fmt = lambda x: '—' if x is None else f'{x:.3f}'
    text = ['# 13 GB 八组时序对照', '',
            '80 道相同 WildChat 题，三种方法各运行一轮，共 240 个完整请求。三组均使用 256 槽分层 LRU。',
            '三组在同一计时口径下记录逐层事件。表中的时延包含计时探针开销。', '',
            '| 方法 | Decode ms/Token | 完整请求 ms | 按需复制/题 | 预取复制/题 | 共同层2–26 Recall@6 % | Top-6全中 % |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm in methods:
        fields = ('decode_ms_per_token','request_ms','decode_demand_copies','decode_prefetch_copies','recall_2_26','exact_2_26')
        text.append('| ' + ' | '.join([labels[arm], *(fmt(summary[arm][k]) for k in fields)]) + ' |')
    text.extend(['', f"新八组第1层 Recall@6 {summary['shifted']['recall_layer1']:.3f}%，"
                 f"完整集合命中率 {summary['shifted']['exact_layer1']:.3f}%。"
                 f"第1–26层等权 Recall@6 {summary['shifted']['recall_all_targets']:.3f}%。",
                 '准确率对请求和相应目标层等权，主集排除首个 decode。原八组第1层按需。', ''])
    for base, values in paired.items():
        point, lo, hi = values['decode_ms_per_token']
        text.append(f'- 新八组减{labels[base]}的 decode 差值为 {point:+.3f} ms/Token，95% 配对区间 [{lo:+.3f}, {hi:+.3f}]。')
    text.extend(['', '配对区间按类别内、请求级重采样 2,000 次。复制计数均为 decode 实际物理复制。',
                 f"显存采样峰值 {proof['peak_sample_bytes']:,} 字节。", '',
                 '## 逐 Token、逐层原始时间', '',
                 '所有时间列单位为微秒。GPU 时间是相对请求起始 CUDA 事件的设备时间，CPU 列使用独立单调时钟。',
                 '实际需要的专家如留有复制事件，可追到精确的 H2D 完成点。缓存中已经就绪而本次未观测到复制时，复制编号和完成点记为 -1。',
                 '第0层的 Gate 等 MoE 专有字段记为 -1。每层汇总的设备时间从该 decode Token 进入开始计算。', '',
                 '```bash',
                 'python3 -B -m moe_am.deepseek_shifted_13g export --kind layers > /tmp/shifted-layers.csv',
                 'python3 -B -m moe_am.deepseek_shifted_13g export --kind copies > /tmp/shifted-copies.csv',
                 'python3 -B -m moe_am.deepseek_shifted_13g export --kind experts > /tmp/shifted-experts.csv',
                 '```', '',
                 '也可用 --method 和 --request 导出一组或单题。三种时间表按方法、请求和复制编号对接。', ''])
    (out/'summary.md').write_text('\n'.join(text), encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir()}
