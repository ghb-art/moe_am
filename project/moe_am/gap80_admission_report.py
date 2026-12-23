"""Paired, category-stratified reporting for the 80-request admission comparison."""
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .common import atomic_json, read_json

VARIANTS = ('python', 'native')
METRICS = {
    'request_ms': '完整请求（ms/题）',
    'decode_ms_per_token': 'decode（ms/Token）',
    'prefill_ms': 'prefill（ms/题）',
    'decode_demand_copies': 'decode 按需复制（次/题）',
    'decode_prefetch_copies': 'decode 预取复制（次/题）',
    'decode_total_copies': 'decode 全部专家复制（次/题）',
}


def quantile(values, q):
    values = sorted(values)
    p = q * (len(values) - 1)
    i = int(p)
    return values[i] + (p-i) * (values[min(i+1, len(values)-1)]-values[i])


def paired(rows):
    grouped = defaultdict(dict)
    for row in rows:
        row['generated_sha256'] = row.get('generated_sha256') or row.get('generation_sha256')
        variant, rid = row['variant'], row['id']
        if variant not in VARIANTS or variant in grouped[rid]:
            raise ValueError('Invalid or duplicate experimental arm for ' + rid)
        grouped[rid][variant] = row
    if len(grouped) != 80:
        raise ValueError('Expected 80 paired unique requests')
    pairs = []
    for rid, arms in grouped.items():
        a, b = (arms[v] for v in VARIANTS)
        for key in ('category', 'index', 'decode_steps', 'generated_sha256',
                    'native_expert_sha256','prediction_sha256','stop_reason'):
            if not a.get(key) or a[key] != b[key]:
                raise ValueError(f'Failed paired check for {rid}, field {key}')
        for row in (a,b):
            n = int(row['decode_steps'])
            row['decode_ms_per_token'] = float(row['decode_ms'])/n if n else None
            row['decode_total_copies'] = int(row['decode_demand_copies']) + int(row['decode_prefetch_copies'])
        pairs.append((a,b))
    return sorted(pairs, key=lambda p: int(p[0]['index']))


def summaries(pairs):
    groups = defaultdict(list)
    for index,(a,b) in enumerate(pairs):
        groups[a['category']].append(index)
    if len(groups) != 8 or {len(v) for v in groups.values()} != {10}:
        raise ValueError('Expected eight categories of ten paired requests')
    results = []
    for key, title in METRICS.items():
        lookup = {i:(float(a[key]),float(b[key])) for i,(a,b) in enumerate(pairs)
                  if a.get(key) is not None and b.get(key) is not None}
        stratified = [[i for i in group if i in lookup] for group in groups.values()]
        if any(not ids for ids in stratified):
            raise ValueError(f'An entire category lacks {title}')
        means = [statistics.fmean(statistics.fmean(lookup[i][side] for i in g)
                                 for g in stratified) for side in (0,1)]
        delta = {i:b-a for i,(a,b) in lookup.items()}
        rng = random.Random(17)
        reps = [statistics.fmean(sum(delta[i] for i in rng.choices(ids,k=len(ids))) / len(ids)
                                 for ids in stratified) for _ in range(2000)]
        results.append(dict(metric=key, title=title, pairs=len(lookup), python=means[0], native=means[1],
                            delta=means[1]-means[0], relative_percent=100*(means[1]/means[0]-1) if means[0] else None,
                            low=quantile(reps,.025), high=quantile(reps,.975)))
    return results


def diagnostic_summary(records):
    output = {}
    for variant in VARIANTS:
        rows = [r for r in records if r['variant']==variant]
        if len(rows)!=8 or len({r['category'] for r in rows})!=8:
            raise ValueError('Expected one diagnostic request per category and variant')
        desc = {}
        combined = []
        for name,key in [('issued','call_ns_issued'),('refused','call_ns_refused')]:
            us = [v/1000 for row in rows for v in row[key]]
            combined.extend(us)
            desc[name] = dict(count=len(us), mean_us=statistics.fmean(us) if us else None,
                              p95_us=quantile(us,.95) if us else None,
                              max_us=max(us) if us else None)
        desc['all'] = dict(count=len(combined), mean_us=statistics.fmean(combined),
                           p95_us=quantile(combined,.95),max_us=max(combined))
        layers = [v for row in rows for layer,v in row['gate_pre_by_layer'].items()
                  if 2<=int(layer)<=26]
        checks = sum(v['checks'] for v in layers)
        desc['gate'] = dict(checks=checks, experts=sum(v['ready'] for v in layers),
                            all_six=sum(v['all6_ready'] for v in layers),
                            unknown=sum(v['unknown'] for v in layers))
        output[variant] = desc
    return output


def report(root):
    root = Path(root)
    work = root/'benchmark'
    with (work/'requests.csv').open(newline='') as handle:
        pairs = paired(list(csv.DictReader(handle)))
    result = summaries(pairs)
    out = root/'report'
    out.mkdir(exist_ok=True)
    with (out/'paired_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    steps = sum(int(a['decode_steps']) for a,_ in pairs)
    lines = ['# FineMoE 风格的预取提交在 WildChat 80 题上的对照','',
             f'同一批 80 题，八类各十题，每个版本各 {steps:,} 次真实 decode。使用同一模型，在同一 worker 中交替运行两种路径。'
             '生成、原生路由、预测及停止原因按请求核对。',
             '', '| 指标 | 原版 | 新版 | 新版减原版 | 配对 95% 区间 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for r in result:
        lines.append('| {title} | {python:.3f} | {native:.3f} | {delta:+.3f} | [{low:+.3f}, {high:+.3f}] |'.format(**r))
    lines += ['', '每题先计算自己的 decode ms/Token，再按请求和类别等权汇总。按类别对配对请求重采样 2,000 次，种子为 17。'
              '每个版本每题计时一次，区间描述这批请求的配对差异，不能单独估计跨轮运行波动。','',
              '两组使用同一 CPU 预测器、384 条固定代表、64 条 LRU 近期历史和一个 H2D 流，最多一笔预取在途。'
              '专家权重的跨 Token 复用关闭。当前比较只改变预取准入和复制提交中的一部分，槽位所有权及按需优先策略沿用原实现。',
              '', '正式计时与另采的逐调用、就绪诊断分别保存。', '',
              '[逐请求正式计时](../benchmark/requests.csv) · [配对汇总](paired_summary.csv)']
    diag = diagnostic_summary(read_json(work/'diagnostics.json'))
    lines.extend(['', '### 独立的八题诊断','',
                  '在实际调度线程计时。从调用缓存的预取入口，到该入口返回。成功表示专家复制已提交，'
                  'GPU 完成复制是另一个时点。每个类别各抽一题，用与正式测试相同的题前历史。','',
                  '| 版本 | 调用次数 | 已提交调用均值/P95（µs） | 全部调用均值/P95（µs） | Gate 前真实专家就绪 | 真实六个全部就绪 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for key in VARIANTS:
        values = diag[key]
        a, issued, gate = values['all'],values['issued'],values['gate']
        label = '原版' if key=='python' else '新版'
        lines.append(f"| {label} | {a['count']:,} | {issued['mean_us']:.1f} / {issued['p95_us']:.1f} | "
                     f"{a['mean_us']:.1f} / {a['p95_us']:.1f} | "
                     f"{100*gate['experts']/(6*gate['checks']):.2f}% | {100*gate['all_six']/gate['checks']:.2f}% |")
    lines.extend(['', '就绪检查在原生 Gate 前、目标层 2–26 执行，同时检查六个真实需求的专家。'
                  '调用时间包含调度、锁和必要的 CUDA API 工作，多个线程可同时推进，调用时间不能直接相加解释端到端差异。'])
    from .gap80_admission_control import EXECUTION
    build = read_json(EXECUTION/'native/build.json')
    ns = build['empty_boundary_ns']['ns_per_call']
    empty = {k:statistics.median(v) for k,v in ns.items()}
    lines.extend(['', f"独立 CPU 空载对照中，调用空 C++ 函数中位数为 {empty['held']:.1f} ns；"
                  f"增加释放并重新获取 Python GIL 后为 {empty['released']:.1f} ns。"
                  '这里没有模型线程竞争，也没有传参、选槽或真实复制。'])
    lines += ['', '### 复现', '',
              '工作目录为 `/opt/moe/project`，使用原 80 题相同的受限控制器配置运行。', '',
              '```bash', "systemd-run --unit=moe-wildchat-native-admission80-v1 --property=WorkingDirectory=/opt/moe/project "
              "--property=CPUQuota=200% --property=MemoryMax=4G --property=Nice=15 "
              "--property='IOReadBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 134217728' --property='IOWriteBandwidthMax=/dev/disk/by-label/MOE_SYSTEM 33554432' "
              "--property='IOReadBandwidthMax=/dev/disk/by-label/MOE_DATA 134217728' --property='IOWriteBandwidthMax=/dev/disk/by-label/MOE_DATA 33554432' "
              "/usr/bin/python3 -B -m moe_am.gap80_admission_control run",
              'python3 -B -m moe_am.gap80_admission_control status', '```', '',
              '逐题顺序和源码哈希见 [配置](../config.json)。']
    atomic_json(out/'diagnostic_summary.json',dict(variants=diag,idle_empty_boundary_ns=empty))
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json', dict(pairs=80, decode_steps_per_variant=steps, metrics=result))
    return result
