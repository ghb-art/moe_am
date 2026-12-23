"""Summarize kernel and whole-request evidence for native CPU-ID reuse."""

from collections import Counter, defaultdict
from statistics import fmean

from .cache_followup_live import require, write_csv
from .common import read_json, sha_file
from .warm_block_handoff_report import _interval, decode
from .warm_lookahead import NATIVE


LABELS = {'lru': '按需 LRU', 'lru_ids': '按需 LRU＋复用 ID',
          'combined': '当前 6544 组合版', 'combined_ids': '组合版＋复用 ID'}
REGION_KEYS = ('lease_prep', 'pre_routed', 'weight_dependency', 'routed_remaining', 'post_routed')


def compare(cells, phase):
    control = next(rows for (_, name), rows in cells.items() if name == 'combined')
    groups = defaultdict(list)
    for (_, name), rows in cells.items():
        for row, expected in zip(rows, control, strict=True):
            fields = NATIVE + (('prediction_sha256', 'anchor_metadata_sha256') if name.startswith('combined') else ())
            require(all(row[key] == expected[key] for key in fields)
                    and row['native_id_source'] == ('cpu_dispatch' if name.endswith('_ids') else 'gate_gpu_capture'),
                    'Actual ordered native or predictive routing changed')
        groups[name].append(rows)

    summaries, paired, raw = [], [], []
    for name in LABELS:
        rounds = groups.get(name)
        if not rounds:
            continue
        raw.extend(dict(phase=phase, **row) for rows in rounds for row in rows)
        flat = [row for rows in rounds for row in rows]

        def mean(key):
            return fmean(float(row[key]) for row in flat)

        summaries.append(dict(phase=phase, method=name, requests=len(rounds[0]), rounds=len(rounds),
                              decode_ms_per_token=fmean(map(decode, flat)), request_ms=mean('request_ms'),
                              tail_drain_ms=mean('tail_drain_ms'),
                              demand_copies=mean('decode_demand_copies'), prefetch_copies=mean('decode_prefetch_copies'),
                              anchor_ID_us=mean('anchor_ID_wait_mean_us') if name.startswith('combined') else None,
                              max_gpu_sample_bytes=max(int(row['device_sample_peak']) for row in flat)))
    pairs = [('lru_ids', 'lru'), ('combined_ids', 'combined'), ('combined', 'lru'),
             ('combined_ids', 'lru_ids')]
    for method, reference in pairs:
        if method not in groups or reference not in groups:
            continue
        order = sorted(r for r, name in cells if name == method)
        for field, number in (('decode_ms_per_token', decode), ('request_ms', lambda r: float(r['request_ms']))):
            diffs = [[number(a) - number(b) for a, b in zip(cells[r, method], cells[r, reference], strict=True)]
                     for r in order]
            deltas = list(map(fmean, zip(*diffs, strict=True)))
            effect, low, high = _interval(deltas, [r['category'] for r in control])
            paired.append(dict(phase=phase, method=method, reference=reference, metric=field,
                               difference=effect, low95=low, high95=high,
                               improves_in_each_round=all(fmean(d) < 0 for d in diffs)))
    return summaries, raw, paired


def diagnostics(root):
    data, fingerprints = [], {}
    for name in LABELS:
        records = read_json(root / 'screen/r0' / name / 'diagnostic.json')
        require(len(records) == 2, 'Two actual requests required for the kernel diagnosis')
        if name.startswith('combined'):
            fingerprints[name] = [(r['id'], r['anchor_sha256'], r['equivalence']) for r in records]
            require(all(e['tokens'] == 8 and e['routed'] >= 56 for _, _, e in fingerprints[name]),
                    'Incomplete numerical check in the short profiles')
        for r in records:
            values = {}
            for clock in ('stream_ns', 'cpu_ns'):
                spans = Counter()
                for row in r['layers']:
                    spans.update(row[clock])
                spans['expert_prep_to_ffn'] = sum(spans[key] for key in REGION_KEYS)
                if clock == 'stream_ns':
                    spans.update(r['outside_ns'])
                for key, value in spans.items():
                    values[clock, key] = (value, None, None)
            counts, active, overlap = Counter(), Counter(), Counter()
            known = set()
            for row in r['kernels']:
                role = row['role']
                if role.startswith('shared_'):
                    role = 'shared'
                counts[role] += row['kernels']
                active[role] += row['active_ns']
                if row['h2d_overlap_ns'] is not None:
                    known.add(role)
                    overlap[role] += row['h2d_overlap_ns']
            for role in active:
                values['actual_kernel', role] = (active[role], counts[role], overlap[role] if role in known else None)
            for (clock, role), (span, count, coincident) in values.items():
                data.append(dict(method=name, id=r['id'], steps=8, scope=clock, phase=role,
                                 ms_per_token=span / 8e6, kernels_per_token=count / 8 if count is not None else None,
                                 h2d_overlap_ms_per_token=coincident / 8e6 if coincident is not None else None,
                                 early_shared_layers=r['moved_shared']))
    require(fingerprints['combined'] == fingerprints['combined_ids'], 'CPU ID reuse failed BF16 smoke equality')
    return data


def report(root, screen, full=None):
    summaries, raw, paired = compare(screen, 'screen')
    effect = next(r for r in paired if (r['method'], r['reference'], r['metric']) ==
                  ('combined_ids', 'combined', 'decode_ms_per_token'))
    eligible = effect['high95'] < 0 and effect['improves_in_each_round']
    if full is not None:
        summary2, raw2, paired2 = compare(full, 'full')
        summaries.extend(summary2)
        raw.extend(raw2)
        paired.extend(paired2)
    observations = diagnostics(root)
    out = root / 'report'
    out.mkdir(exist_ok=True)
    fields = dict.fromkeys(k for row in raw for k in row)
    raw = [{k: row.get(k, '') for k in fields} for row in raw]
    outputs = [('system.csv', summaries), ('paired.csv', paired), ('requests.csv', raw),
               ('kernel_and_boundary_times.csv', observations)]
    for name, rows in outputs:
        write_csv(out / name, rows)
    lines = ['# 6544 的 Gate、attention 和专家计算补测', '',
             '沿用 24 GB 采样目标、895 槽分层暖缓存，使用现有固定 WildChat 顺序。'
             '短诊断每组两题各八步，正式筛选为同序十题两轮。', '',
             '| 方法 | 阶段 | Decode ms/Token | 请求秒 | 按需／预取复制每题 |',
             '| --- | --- | ---: | ---: | ---: |']
    for row in summaries:
        lines.append(f"| {LABELS[row['method']]} | {row['phase']} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['request_ms']/1000:.3f} | {row['demand_copies']:.1f}／{row['prefetch_copies']:.1f} |")
    lines += ['', f"筛选中组合版复用 ID 的配对差为 {effect['difference']:+.3f} ms/Token"
              f"，95% 区间 [{effect['low95']:+.3f}, {effect['high95']:+.3f}]。"
              + (' 已通过筛选。' if eligible else ' 两轮结果未达到进入 80 题复测的条件。'), '',
              '| 八步短诊断 ms/Token | LRU | 当前组合版 |', '| --- | ---: | ---: |']

    def value(method, scope, phase):
        return fmean(r['ms_per_token'] for r in observations if
                     (r['method'], r['scope'], r['phase']) == (method, scope, phase))

    categories = [('模型流的层入口到 attention 输出', 'stream_ns', 'attention'),
                  ('同段实际 GPU kernel（含入口归一化）', 'actual_kernel', 'attention'),
                  ('原生 Gate 实际 GPU kernel', 'actual_kernel', 'gate'),
                  ('真实 ID 拷贝及主机等待', 'cpu_ns', 'ID_transfer_CPU_wall'),
                  ('真实 ID 转列表', 'cpu_ns', 'ID_unpack'),
                  ('真实需求登记', 'cpu_ns', 'demand_registration'),
                  ('专家准备到 FFN 输出的模型流区间', 'stream_ns', 'expert_prep_to_ffn'),
                  ('路由专家实际 GPU kernel', 'actual_kernel', 'routed'),
                  ('共享分支实际 GPU kernel', 'actual_kernel', 'shared'),
                  ('生成头实际 GPU kernel', 'actual_kernel', 'head'),
                  ('层间模型流区间', 'stream_ns', 'between_layers')]
    for description, scope, key in categories:
        lines.append(f"| {description} | {value('lru',scope,key):.3f} | {value('combined',scope,key):.3f} |")
    lines += ['', 'GPU kernel 时间以 CUPTI 运行记录为准。模型流区间还包含流等待与提交间隙。'
              'CPU 时间与模型流时间分别展示。真实 ID 校验保持有序六项，并与封存原生输出逐请求比对。',
              '', '[短程分项数据](kernel_and_boundary_times.csv) · [配对结果](paired.csv) · [逐题数据](requests.csv)', '']
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return eligible, {name: sha_file(out / name) for name in ['summary.md', *(n for n, _ in outputs)]}
