"""Account for current 6544 versus LRU on aligned real decode events."""

from collections import Counter, defaultdict
import csv
from statistics import fmean

from . import warm_block_latest_timeline as ctl
from .cache_followup_live import require, write_csv
from .cache_followup_queue import checked_outputs
from .common import sha_file
from .warm_block_handoff_report import _interval, decode
from .warm_block_layer_report import PHASES, load, summarize_request


SUMMARY_PHASES = (
    ('attention', '层入口 → attention 输出', ('attention',)),
    ('attention_to_gate', 'attention 输出 → Gate 入口', ('attention_to_gate',)),
    ('gate', '真实 Gate 入口 → 输出', ('gate',)),
    ('ids_handoff', 'Gate 输出 → 专家处理入口', ('ids_handoff',)),
    ('expert_prep', '准备专家槽、提交复制和提前计算共享分支', ('lease_prep', 'pre_routed')),
    ('weight_dependency', '显式等待专家权重', ('weight_dependency',)),
    ('routed_remaining', '路由计算区间扣除显式权重等待', ('routed_remaining',)),
    ('remainder', '共享分支余下工作、dense FFN、层间与生成头等',
     ('post_routed', 'ffn_to_exit', 'dense_ffn', 'outside_blocks')),
    ('timeline_total', '模型流合计', ('timeline_total',)),
)
ID_NAMES = ('Gate 输出 → 发起 ID 拷贝', '真实 ID 拷贝与 CPU 等待', '把真实 ID 转成列表',
            '准备真实需求键', '登记真实需求', '登记后 → 进入专家处理')
ROLES = {'attention': '入口归一化及 attention', 'gate': '原生 Gate', 'routed': '路由专家',
         'shared': '共享分支', 'head': '生成头'}


def one_request(payload, item):
    tokens = payload['tokens']
    host = payload['cpu_id_ns']
    steps = len(tokens)
    require((payload['id'], payload['index'], payload['steps'], len(host)) ==
            (item['id'], int(item['index']), int(item['decode_steps']), steps), 'Inconsistent timeline row')
    totals, layers = summarize_request(tokens)
    require(sum(row[3] for _, _, marks in tokens for row in marks) == int(item['decode_demand_copies']),
            'Demand copies differ from the request ledger')
    cpu_totals = Counter()
    for (_, _, marks), per_id in zip(tokens, host, strict=True):
        for i, (layer, times) in enumerate(zip(marks[1:], per_id, strict=True), 1):
            require(sum(times) == layer[1][4] - layer[1][3], 'CPU dispatch phases do not close')
            cpu_totals.update(dict(zip(ctl.CPU_ID_PHASES, times, strict=True)))
            layers[i]['cpu_attention_to_gate_ns'] = layers[i].get('cpu_attention_to_gate_ns', 0) + (
                layer[1][2] - layer[1][1]) / (steps * 1000)
    cpu = {k: cpu_totals[k] / (steps * 1e6) for k in ctl.CPU_ID_PHASES}
    cpu['gate_output_to_cpu_id'] = sum(cpu[k] for k in ctl.CPU_ID_PHASES[:3])
    cpu['cpu_id_to_expert_dispatch'] = sum(cpu[k] for k in ctl.CPU_ID_PHASES[3:])
    return totals, layers, cpu


def compare(left, right, categories, labels):
    rows = []
    for key, label in labels.items():
        a, b = [[r[key] for r in values] for values in (left, right)]
        effect, low, high = _interval([y-x for x, y in zip(a, b, strict=True)], categories)
        rows.append(dict(phase=key, label=label, lru=fmean(a), current=fmean(b),
                         difference=effect, low95=low, high95=high))
    return rows


def kernel_reference():
    with (ctl.previous.ROOT / 'report/kernel_and_boundary_times.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    out = []
    for role, label in ROLES.items():
        values = [[float(row['ms_per_token']) for row in rows if row['scope'] == 'actual_kernel'
                   and row['phase'] == role and row['method'] == method] for method in ctl.METHODS]
        require(all(len(v) == 2 for v in values), f'Missing exact-variant kernel reference for {role}')
        a, b = map(fmean, values)
        out.append(dict(phase=role, label=label, lru=a, current=b, difference=b-a))
    return out


def paired_regimes(totals, a, b):
    for token_a, token_b in zip(a['tokens'], b['tokens'], strict=True):
        for i, (left, right) in enumerate(zip(token_a[2], token_b[2], strict=True)):
            if not i:
                continue
            if left[3] == right[3] == 0:
                group = 'both_no_copies_no_wait' if left[2] == right[2] == 0 else 'both_no_copies_with_wait'
            elif right[3] < left[3]:
                group = 'current_fewer_demand_copies'
            elif right[3] > left[3]:
                group = 'current_more_demand_copies'
            else:
                group = 'same_positive_demand_copies'
            stats = totals[group]
            stats['events'] += 1
            for name, row in zip(('lru', 'current'), (left, right), strict=True):
                stats[name + '_layer_us'] += (row[0][-1] - row[0][0]) / 1000
                stats[name + '_weight_wait_us'] += row[2] / 1000
                stats[name + '_attention_to_gate_us'] += (row[0][2] - row[0][1]) / 1000


def report(cfg):
    folder = ctl.ROOT / 'full'
    sealed = ctl.reference_rows(cfg)
    measured = {}
    for method in ctl.METHODS:
        _, measured[method] = ctl.prior.read_cell(folder, cfg, 0, method, len(cfg['full_ids']))
    left, right = [measured[method] for method in ctl.METHODS]
    reqs, traces, cpus = [], defaultdict(list), defaultdict(list)
    by_layer, regimes = defaultdict(list), defaultdict(Counter)
    categories = [row['category'] for row in left]
    for index, rows in enumerate(zip(left, right, strict=True)):
        pair = []
        for method, row in zip(ctl.METHODS, rows, strict=True):
            ctl.validate_request(row, sealed[method][index])
            payload = load(folder / 'r0' / method / f'timeline/{index:03d}.json.gz')
            stages, layers, cpu = one_request(payload, row)
            reqs.append(dict(method=method, id=row['id'], category=row['category'], steps=row['decode_steps'],
                             diagnostic_decode_ms_per_token=decode(row),
                             demand_copies=row['decode_demand_copies'], prefetch_copies=row['decode_prefetch_copies'],
                             **stages, **{f'cpu_{k}': v for k, v in cpu.items()}))
            traces[method].append(stages)
            cpus[method].append(cpu)
            by_layer[method].append(layers)
            pair.append(payload)
        paired_regimes(regimes, *pair)

    def aggregate(stages):
        return {key: sum(stages[k] for k in pieces) for key, _, pieces in SUMMARY_PHASES}

    phases = compare(*(list(map(aggregate, traces[method])) for method in ctl.METHODS), categories,
                     {key: label for key, label, _ in SUMMARY_PHASES})
    fine = compare(*(traces[method] for method in ctl.METHODS), categories,
                   {**PHASES, 'ids_handoff': 'Gate 输出到专家处理入口',
                    'lease_prep': '进入专家处理到专家槽和复制准备结束', 'timeline_total': '模型流合计'})
    host = compare(*(cpus[method] for method in ctl.METHODS), categories,
                   dict(zip(ctl.CPU_ID_PHASES, ID_NAMES, strict=True),
                        gate_output_to_cpu_id='Gate 输出 → CPU 真正拿到 ID',
                        cpu_id_to_expert_dispatch='CPU 拿到 ID → 进入专家处理'))
    layers = []
    for i in range(27):
        a, b = [[row[i] for row in by_layer[method]] for method in ctl.METHODS]
        row = dict(layer=i, source_of_group_lookup=i in (1, 5, 9, 13, 17, 21, 25))
        for key in dict.fromkeys(k for r in (*a, *b) for k in r):
            x, y = fmean(r.get(key, 0) for r in a), fmean(r.get(key, 0) for r in b)
            label = key.removesuffix('_ns') + ('_us' if key.endswith('_ns') or key in PHASES else '')
            row.update({f'lru_{label}': x, f'current_{label}': y, f'difference_{label}': y-x})
        layers.append(row)
    layer_fields = dict.fromkeys(k for row in layers for k in row)
    layers = [{k: row.get(k) for k in layer_fields} for row in layers]
    conditionals = [dict(regime=name, events=r['events'], **{k: v/r['events'] for k, v in r.items()
                     if k != 'events'}) for name, r in sorted(regimes.items())]
    require(sum(r['events'] for r in conditionals) == sum(int(r['decode_steps']) for r in left)*26,
            'MoE layer-step classification does not close')
    kernel = kernel_reference()
    out = ctl.ROOT / 'report'
    ctl.budget(2 << 20)
    out.mkdir(exist_ok=True)
    tables = {'phases.csv': phases, 'phases_detail.csv': fine, 'cpu_id_path.csv': host,
              'by_layer.csv': layers, 'paired_copy_conditions.csv': conditionals,
              'kernel_reference.csv': kernel, 'by_request.csv': reqs}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    steps = sum(int(row['decode_steps']) for row in left)
    lines = ['# 当前 6544 与按需 LRU 的逐层耗时对照', '',
             f'两组共用 24 GB 显存采样目标、895 槽分层暖 LRU、原生真实 ID 复用。'
             f'同序配对 {len(left)} 题、{steps} 个真实 decode 步。预测组采用 384＋LRU64、'
             'a:m 40:60、整专家搬运、单笔预取在途及 6/5/4/4 分组。', '',
             '## 上轮无逐层探针的正式性能', '',
             '| 方法 | 请求 ms | Decode ms/Token | 每题按需复制 | 每题预取复制 | 每题总搬运 GB |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method, label in zip(ctl.METHODS, ('按需 LRU', '当前 6544'), strict=True):
        rows = sealed[method]
        mean = lambda k: fmean(float(row[k]) for row in rows)
        lines.append(f"| {label} | {mean('request_ms'):.3f} | {fmean(map(decode, rows)):.3f} | "
                     f"{mean('decode_demand_copies'):.2f} | {mean('decode_prefetch_copies'):.2f} | "
                     f"{mean('decode_transfer_bytes')/1e9:.3f} |")

    def add_table(title, rows):
        lines.extend(['', '## ' + title, '', '| 区间 | LRU | 当前 6544 | 差值 |',
                      '| --- | ---: | ---: | ---: |'])
        lines.extend(f"| {r['label']} | {r['lru']:.3f} | {r['current']:.3f} | {r['difference']:+.3f} |"
                     for r in rows)

    add_table('同轮诊断的模型流耗时（ms/Token）', phases)
    add_table('同轮诊断的 CPU 时间（ms/Token）', host)
    add_table('上轮同实现的短程 GPU 算子时间（ms/Token）', kernel)
    lines.extend(['', '## 当前 Token 开始到该层路由专家计算结束', '',
                  '| 物理层 | LRU ms | 当前 6544 ms | 累计差值 ms |', '| --- | ---: | ---: | ---: |'])
    for i in (1, 2, 6, 12, 25, 26):
        row = layers[i]
        lines.append(f"| {i} | {row['lru_routed_end_from_token_us']/1000:.3f} | "
                     f"{row['current_routed_end_from_token_us']/1000:.3f} | "
                     f"{row['difference_routed_end_from_token_us']/1000:+.3f} |")
    zero = next(r for r in conditionals if r['regime'] == 'both_no_copies_no_wait')
    lines.extend(['', f"两组都没有本层新发按需复制、也没有显式权重等待的 {zero['events']:,} 个层步里，"
                  f"平均层耗时为 {zero['lru_layer_us']/1000:.3f} → {zero['current_layer_us']/1000:.3f} ms。"
                  '这部分按层步直接平均。', '',
                  '模型流区间包含算子、等待和提交间隙，真实 CUDA 算子时长来自此前两题各八步的独立短程记录。'
                  'CPU 墙钟与模型流时间存在重叠，应分别解读。'
                  '模型流逐层探针用于定位差异，无探针轮用于比较实际速度。'
                  '除已注明的层步计数外，先在请求内按实际步数平均，再对请求等权。', '',
                  '[全部阶段](phases_detail.csv) · [逐层](by_layer.csv) · '
                  '[按搬运情况分组](paired_copy_conditions.csv) · [逐请求](by_request.csv)', ''])
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    outputs = {name: sha_file(out / name) for name in (*tables, 'summary.md')}
    checked_outputs(out, outputs)
    return outputs
