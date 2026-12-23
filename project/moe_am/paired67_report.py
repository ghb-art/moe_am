"""Summarize the quiet paired requests and chart the independent diagnostics."""

from collections import Counter, defaultdict
import csv
import gzip
import json
from random import Random
from statistics import fmean

from .cache_followup_live import require, write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file
from .gap80_probe import EventClock
from .warm_block_kernel_phases import merged_intervals

METHODS = ('lru', 'paired67')
PHASES = dict(attention='Layer entry to attention',
              norm_launch='Attention to Gate',
              gate_ids='Gate to native CPU IDs',
              expert_prepare='Expert acquisition and preparation',
              quota='Exposed top-five wait',
              real_weight_wait='Native weight wait',
              routed='Routed interval after weight wait',
              other='Dense, shared remainder, head and gaps')
NATIVE = ('id', 'category', 'decode_steps', 'generated_sha256', 'native_expert_sha256',
          'stop_reason', 'prefill_lru_sha256')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def load_probe(stage, index, method):
    with gzip.open(stage/f'{index:02d}_{method}.json.gz', 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def paired_ci(values, seed=17, draws=2000):
    """Resample a whole paired request within each of the eight categories."""
    groups = defaultdict(list)
    for category, value in values:
        groups[category].append(value)
    rng = Random(seed)
    scores = sorted(fmean(fmean(rng.choices(group, k=len(group))) for group in groups.values())
                    for _ in range(draws))
    return fmean(fmean(group) for group in groups.values()), (scores[49], scores[1949])


def paired_rows(stage):
    raw = read_csv(stage/'timing.csv')
    pairs = defaultdict(dict)
    for row in raw:
        idx = int(row['index'])
        require(row['method'] in METHODS and row['method'] not in pairs[idx], 'Duplicate or foreign quiet row')
        pairs[idx][row['method']] = row
    require(set(pairs) == set(range(80)), 'Unexpected quiet timing indices')
    for pair in pairs.values():
        require(set(pair) == set(METHODS) and all(pair['lru'][k] == pair['paired67'][k] for k in NATIVE),
                'True routing, generation or initial LRU state differs')
    return pairs


def number(row, key):
    return float(row[key])


def interval_sum(windows):
    return sum(hi-lo for lo, hi in merged_intervals(windows))


def intersection(windows, other):
    a, b = merged_intervals(windows), merged_intervals(other)
    i = j = total = 0
    while i < len(a) and j < len(b):
        left, right = a[i], b[j]
        total += max(0, min(left[1], right[1])-max(left[0], right[0]))
        if left[1] <= right[1]:
            i += 1
        else:
            j += 1
    return total


def split_timeline(index, method, trace):
    quota = {(s, l): v for s, l, v in trace['quota']}
    true_ready = {(s, l): len(ids) for s, l, ids in trace['native_ready']}
    records = defaultdict(Counter)
    layers = []
    model_spans = []
    shared_spans = []
    for t, (begin, end, layer_rows) in enumerate(trace['tokens']):
        token = records[t]
        token['model_total'] = end[0] - begin[0]
        for l, (gpu, cpu, wait, copies, _) in enumerate(layer_rows):
            checkpoint = quota.get((t, l), {})
            spent = checkpoint.get('quota_exit', 0)-checkpoint.get('quota_enter', 0)
            finish = dict(index=index, method=method, step=t, layer=l,
                          gate_ms=(gpu[2]-begin[0])/1e6 if l else None,
                          ffn_done_ms=(gpu[-2]-begin[0])/1e6,
                          layer_ms=(gpu[-1]-gpu[0])/1e6,
                          true_ready=true_ready.get((t, l)), new_demand_copies=copies,
                          quota_ms=spent/1e6, native_weight_wait_ms=wait/1e6)
            layers.append(finish)
            if not l:
                continue
            model_spans.extend(((gpu[0], gpu[1]), (gpu[2], gpu[3]), (gpu[6], gpu[7])))
            if 'shared_enter' in checkpoint:
                shared_spans.append((checkpoint['shared_enter'], checkpoint['shared_exit']))
            quota_before_expert = spent if checkpoint.get('quota_exit', 0) <= gpu[6] else 0
            token.update(attention=gpu[1]-gpu[0], norm_launch=gpu[2]-gpu[1],
                         gate_ids=gpu[4]-gpu[2],
                         expert_prepare=gpu[6]-gpu[4]-quota_before_expert,
                         quota=spent, real_weight_wait=wait, routed=gpu[7]-gpu[6]-wait)
        token['other'] = token['model_total']-sum(token[p] for p in PHASES if p != 'other')
        require(min(token.values()) >= -20_000, 'Diagnostic model timeline does not conserve time')
    import math
    steps = trace['steps']
    totals = {k: fmean(r[k]/1e6 for r in records.values()) for k in ('model_total', *PHASES)}
    copy_spans = [(r['start_gpu_ns'], r['end_gpu_ns']) for r in trace['transfers']]
    shared = interval_sum(shared_spans)
    clock_data = trace['clock']
    clock = EventClock(clock_data['anchors'], None if clock_data['valid'] else clock_data['reason'])
    zero = trace['model_gpu_zero_on_clock_ns']
    # Compute a conservative intersection for the group worker bracket. CPU
    # worker time includes D2H wait and both forecasts, GPU bracket may include
    # submission gaps. Independent CUPTI work is reported at its own scope.
    host_model = []
    for start, end in merged_intervals(model_spans):
        low = clock.bounds(zero + start)[1]
        high = clock.bounds(zero + end)[0]
        if low is not None and high is not None and low < high:
            host_model.append((low, high))
    worker = [(p['worker_started_ns'], p['cpu_result_ready_ns']) for p in trace['predictions']]
    group = interval_sum(worker)
    totals.update(index=index, method=method, steps=steps,
                  true_ready=fmean(true_ready.values()), true_all_ready=fmean(n == 6 for n in true_ready.values()),
                  shared_bracket_ms=shared/steps/1e6,
                  shared_h2d_bracket_overlap_ms=intersection(shared_spans, copy_spans)/steps/1e6,
                  group_worker_ms=group/steps/1e6,
                  group_worker_on_active_model_brackets_lower=(
                      intersection(worker, host_model)/group if clock_data['valid'] and group else None),
                  clock_valid=clock_data['valid'])
    return totals, layers


def charts(out, phases, layers, demo):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.hashsalt': 'paired67', 'axes.labelcolor': '#263549', 'axes.titlepad': 12})
    colors = dict(lru='#39749d', paired67='#d36a32')
    labels = dict(lru='Demand LRU', paired67='Paired 67 + strict five')
    summaries = {method: {key: fmean(row[key] for row in phases if row['method']==method)
                          for key in PHASES} for method in METHODS}
    fig, (ax, delta) = plt.subplots(1, 2, figsize=(12.2, 5.5),
                                   gridspec_kw={'width_ratios':[1.8, 1]}, layout='constrained')
    names = list(PHASES.values())
    positions = list(range(len(names)))
    for method, offset in zip(METHODS, (-.17, .17), strict=True):
        ax.barh([i+offset for i in positions], list(summaries[method].values()), .31,
                color=colors[method], label=labels[method])
    ax.set(yticks=positions, yticklabels=names, xlabel='Diagnostic ms per decode token')
    ax.invert_yaxis()
    ax.legend(loc='lower right')
    change = [summaries['paired67'][key]-summaries['lru'][key] for key in PHASES]
    delta.barh(positions, change, .52, color=['#c95630' if x >= 0 else '#39749d' for x in change])
    delta.axvline(0, color='#4b596c', lw=1)
    delta.set(yticks=positions, yticklabels=[], xlabel='Paired 67 minus LRU (ms)', title='Change')
    delta.invert_yaxis()
    for i, x in enumerate(change):
        delta.annotate(f'{x:+.2f}', (x, i), xytext=(5 if x >= 0 else -5, 0),
                       textcoords='offset points', va='center', ha='left' if x >= 0 else 'right')
    delta.margins(x=.28)
    fig.suptitle('Decode cost by model-stream interval | 8 paired requests')
    fig.savefig(out/'decode_breakdown.svg')
    plt.close(fig)

    by_request = defaultdict(list)
    for row in layers:
        by_request[row['method'], row['index'], row['layer']].append(row)
    fig, (ax, gap) = plt.subplots(2, 1, sharex=True, figsize=(11.1, 7.2), layout='constrained')
    all_ms = {}
    all_gate = {}
    for method in METHODS:
        ffns, gates = [], []
        for layer in range(27):
            buckets = [v for (m, _, l), v in by_request.items() if m==method and l==layer]
            ffns.append(fmean(fmean(r['ffn_done_ms'] for r in v) for v in buckets))
            gates.append(fmean(fmean(r['gate_ms'] for r in v) for v in buckets) if layer else None)
        all_ms[method], all_gate[method] = ffns, gates
        ax.plot(range(27), ffns, color=colors[method], label=labels[method], marker='.', lw=1.6)
        ax.plot(range(27), gates, color=colors[method], linestyle=':', lw=1.35)
    gap.plot(range(27), [a-b for a, b in zip(all_ms['paired67'], all_ms['lru'])],
             color='#bd532d', label='MoE / dense output', marker='.')
    gap.plot(range(1, 27), [a-b for a, b in zip(all_gate['paired67'][1:], all_gate['lru'][1:])],
             color='#b58036', label='Gate entry', linestyle=':')
    gap.axhline(0, color='#7b8794', lw=.8)
    for l in range(2, 27, 2):
        gap.axvline(l+.5, color='#e1e5e9', lw=.6, zorder=0)
    ax.set(ylabel='ms from token start', title='Layer progression | solid output, dotted Gate')
    ax.legend()
    gap.set(ylabel='Paired 67 minus LRU (ms)', xlabel='Physical layer',
            xticks=[0, 1, *range(2, 27, 2)])
    gap.legend()
    fig.savefig(out/'layer_progress.svg')
    plt.close(fig)

    if not demo:
        return []
    fig, axes = plt.subplots(len(demo), 1, figsize=(12.5, 3.9*len(demo)),
                             layout='constrained', squeeze=False)
    illustrative = []
    for ax, (name, trace, row, position) in zip(axes[:, 0], demo):
        step, layer = row['step'], row['target']
        g = trace['tokens'][step][2][layer][0]
        clock = EventClock(trace['clock']['anchors'], None if trace['clock']['valid'] else trace['clock']['reason'])
        gpu_zero = trace['model_gpu_zero_on_clock_ns']
        model_reference = g[0]
        span = -1, (g[-1]-model_reference)/1e6+.5
        def gx(ns):
            return (ns-model_reference)/1e6
        def point(lo, hi):
            origin_lo, origin_hi = clock.bounds(model_reference+gpu_zero)
            if lo is None or origin_lo is None:
                return None
            return (lo-origin_hi)/1e6, (hi-origin_lo)/1e6

        def band(y, start, end, color, series):
            if end > start:
                ax.barh(y, end-start, left=start, color=color, height=.52, alpha=.9)
                illustrative.append(dict(case=name, request_index=position, step=step, layer=layer,
                                         lane=series, start_ms=start, end_ms=end))

        for lo, hi, color, label in ((g[0], g[1], '#39749d', 'Attention envelope'),
            (g[2], g[3], '#526cae', 'Native Gate'), (g[6], g[7], '#5b8654', 'Native routed interval')):
            band(2, gx(lo), gx(hi), color, label)
        stamps = dict(((s, l), values) for s, l, values in trace['quota']).get((step, layer), {})
        if 'shared_enter' in stamps:
            band(2, gx(stamps['shared_enter']), gx(stamps['shared_exit']), '#21a18b', 'Early shared MLP')
        if 'quota_enter' in stamps:
            band(2, gx(stamps['quota_enter']), gx(stamps['quota_exit']), '#d19942', 'Exposed quota wait')
        shown_copies = [r for r in trace['transfers'] if r['start_gpu_ns'] < g[-1] and r['end_gpu_ns'] >= g[0]-1_000_000]
        for copy in shown_copies:
            band(1, gx(copy['start_gpu_ns']), gx(copy['end_gpu_ns']),
                 '#e69b54' if copy['kind']=='prefetch' else '#bd5741',
                 f"{copy['kind']} L{copy['layer']} E{copy['expert']}")
        span = (min(span[0], *(gx(r['start_gpu_ns']) for r in shown_copies)) if shown_copies else span[0], span[1])
        for field, color, label in (('cpu_ready_ns', '#73589a', 'Predicted IDs'),
                                    ('ids_ns', '#30596b', 'Native IDs'),
                                    ('finish_ns', '#398752', 'Five confirmed')):
            bound = point(row[field], row[field])
            if bound is not None:
                lo, hi = bound
                band(0, lo, hi, color, label)
                ax.annotate(label, ((lo+hi)/2, 0), xytext=(0, -18 if field=='ids_ns' else 12),
                            textcoords='offset points', ha='center', fontsize=8)
                span = min(span[0], lo-.2), max(span[1], hi+.25)
        ax.set(xlim=span, yticks=[0,1,2], yticklabels=['CPU timestamps','Whole experts H2D','GPU model'],
               xlabel='ms from layer entry',
               title=f'{name} | fixed request {position+1}, token {step}, layer {layer}')
        if not trace['clock']['valid']:
            ax.text(.03, .08, 'CPU alignment unavailable', transform=ax.transAxes, color='#805e41')
    fig.suptitle('Blue attention · violet Gate · green routed · teal shared · gold quota\n'
                 'H2D orange prefetch · brick demand')
    fig.savefig(out/'transfer_timeline.svg')
    plt.close(fig)
    return illustrative


def report(root, budget):
    setup_proof = read_json(root/'run/complete.json')
    owner = read_json(root/'owners/paired67.json')
    require(setup_proof['passed'] and setup_proof['rows'] == 176 and owner['gpu']
            and owner['sha256'] == sha_file(root/'run/complete.json')
            and setup_proof['setup_sha256'] == sha_file(setup_proof['setup_path']),
            'Model run was not sealed with verified release')
    stage = root/'run'
    checked_outputs(stage, setup_proof['files'])
    pairs = paired_rows(stage)
    cfg = read_json(root/'config.json')
    out = root/'report'
    out.mkdir(exist_ok=True)
    phases, layers, demo = [], [], {}
    for pos in cfg['diagnostic_indices']:
        for method in METHODS:
            trace = load_probe(stage, pos, method)
            phase, rows = split_timeline(pos, method, trace)
            phases.append(phase)
            layers.extend(rows)
            if method != 'paired67':
                continue
            for row in trace['forecasts']:
                if row['step'] == 0:
                    continue
                if row['natural_ready'] == 5:
                    demo.setdefault('Natural five', (trace, row, pos))
                elif row['forced_copies'] and len(row['true_ready']) < 6:
                    demo.setdefault('Forced five', (trace, row, pos))
    budget(16 << 20)
    illustrations = charts(out, phases, layers, [(k, *v) for k,v in demo.items()])
    write_csv(out/'phase_by_request.csv', phases)
    write_csv(out/'step_by_layer.csv', layers)
    if illustrations:
        write_csv(out/'illustrative_intervals.csv', illustrations)
    write_csv(out/'requests.csv', [pair[m] for pair in pairs.values() for m in METHODS])

    quality = read_csv(stage/'quality_by_request_layer.csv')
    per_layer = defaultdict(list)
    for row in quality:
        per_layer[int(row['layer']), row['main']].append(row)
    qrows = []
    for (layer, main), rows in sorted(per_layer.items()):
        qrows.append(dict(layer=layer, main=main, requests=len(rows),
                          recall=fmean(number(r,'hits')/(6*number(r,'events')) for r in rows),
                          exact=fmean(number(r,'exact')/number(r,'events') for r in rows),
                          offer_coverage=fmean(number(r,'coverage')/(6*number(r,'events')) for r in rows),
                          natural_five=fmean(number(r,'natural_top5')/number(r,'events') for r in rows)))
    write_csv(out/'quality_by_layer.csv', qrows)
    quality_main = [x for x in qrows if x['main']=='True']

    def avg(method, key, per_step=False):
        return fmean(number(pair[method], key)/(int(pair[method]['decode_steps']) if per_step else 1)
                     for pair in pairs.values() if not per_step or int(pair[method]['decode_steps']))

    def delta(field, per_step=False):
        return paired_ci([(x['lru']['category'],
            (number(x['paired67'], field)-number(x['lru'], field))/(int(x['lru']['decode_steps']) if per_step else 1))
            for x in pairs.values() if not per_step or int(x['lru']['decode_steps'])])

    decode_gap, decode_ci = delta('decode_ms', True)
    request_gap, request_ci = delta('request_ms')
    detailed = {m:{k:fmean(x[k] for x in phases if x['method']==m)
                   for k in ('model_total', 'true_ready', 'true_all_ready', *PHASES)}
                for m in METHODS}
    prefetch = [p['paired67'] for p in pairs.values()]
    gates = sum(number(r,'events') for r in prefetch)
    top5 = sum(number(r,'natural_top5') for r in prefetch)/gates
    natural_forecast = sum(number(r,'natural_ids') for r in prefetch)/gates
    total_forced = sum(number(r,'forced') for r in prefetch)
    wrong = sum(number(r,'forced_wrong') for r in prefetch)
    wrong_gb = wrong*17_301_504/len(prefetch)/1e9
    tab = ['# 双层 67 预取与同条件按需 LRU',
           '', '80 道 WildChat 题。两组逐题从空专家映射开始，由本题 prefill 填充。每题的首个 decode 前，驻留专家及 LRU 次序逐层核对一致。原生专家选择、生成及停止原因全部一致。',
           '', '| 方法 | 完整请求 ms | Decode ms/Token | 每题按需复制 | 每题预取复制 | 每题 decode 搬运 GB |',
           '|---|---:|---:|---:|---:|---:|']
    for method, name in zip(METHODS, ('按需 LRU', '双层 67'), strict=True):
        tab.append(f"| {name} | {avg(method,'request_ms'):.2f} | {avg(method,'decode_ms',True):.3f} | "
                   f"{avg(method,'decode_demand_copies'):.2f} | {avg(method,'decode_prefetch_copies'):.2f} | "
                   f"{avg(method,'decode_transfer_bytes')/1e9:.3f} |")
    tab += ['', f'双层 67 相对按需 LRU 的配对差为 **{decode_gap:+.3f} ms/Token**，95% 区间 '
                f'[{decode_ci[0]:+.3f}, {decode_ci[1]:+.3f}]。完整请求差为 **{request_gap:+.2f} ms**，'
                f'95% 区间 [{request_ci[0]:+.2f}, {request_ci[1]:+.2f}]。按类别内整题重采样 2,000 次。',
            '', f"第 1–26 层主集的 Top-6 Recall 为 **{fmean(r['recall'] for r in quality_main):.2%}**，"
                f"完整命中率为 **{fmean(r['exact'] for r in quality_main):.2%}**。"
                f"自然需求点已经收到预测 ID 的比例为 **{natural_forecast:.2%}**，"
                f"预测前五全部驻留并完成的比例为 **{top5:.2%}**。",
            '', f'强制补齐共发起 **{total_forced:,.0f}** 笔复制，其中 **{wrong:,.0f}** 笔在提交时已知该层不需要，'
                f'相当于每题 **{wrong_gb:.3f} GB**。所有有效层步完成前五检查。'
                f"队列 2 每题平均晋升 **{avg('paired67','secondary_promoted'):.2f}** 次，"
                f"优先选其槽作为受害者 **{avg('paired67','secondary_evicted'):.2f}** 次，"
                f"超过三条后直接移除 **{avg('paired67','secondary_trimmed'):.2f}** 条。",
            '', '| 正式请求中模型线程的等待 | 双层 67 ms/Token |',
            '|---|---:|',
            f"| 已进入等待后仍未收到预测 ID | {avg('paired67','quota_id_wait_ns',True)/1e6:.3f} |",
            f"| ID 就绪后等待前五完成与归队 | {avg('paired67','quota_after_id_ns',True)/1e6:.3f} |",
            f"| 后台组处理墙钟，含等输入和交付 | {avg('paired67','group_worker_ms',True):.3f} |",
            '', '模型线程的等待可与先前已提交的 GPU 工作重叠。后台区间也可与主线程并行，各项不能直接加到正式 decode 差值上。',
            '', '## 独立时间诊断',
            '', '| 模型流区间 | 按需 LRU ms/Token | 双层 67 ms/Token | 差值 ms/Token |',
            '|---|---:|---:|---:|']
    zh = ('层入口到 attention 输出', 'attention 输出到 Gate', 'Gate 到真实 ID',
          '专家获取及提交准备', '补足前五的暴露区间', '显式等待真实专家权重',
          '路由区间扣除权重等待', 'Dense、共享分支余量、生成头及间隙')
    for key, label in zip(PHASES, zh, strict=True):
        a, b = (detailed[m][key] for m in METHODS)
        tab.append(f'| {label} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    a, b = (detailed[m]['model_total'] for m in METHODS)
    tab.append(f'| 整段模型前向 | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    q = [x for x in phases if x['method']=='paired67']
    shared = fmean(x['shared_bracket_ms'] for x in q)
    overlap = fmean(x['shared_h2d_bracket_overlap_ms'] for x in q)
    tab += ['', f'另选 8 题做时间诊断。真实六个专家在 CPU 收到原生 ID 时全部就绪的比例，'
                 f"按需 LRU 为 **{detailed['lru']['true_all_ready']:.2%}**，"
                 f"双层 67 为 **{detailed['paired67']['true_all_ready']:.2%}**。",
            '', f'为补足前五而提前提交的共享分支，其 GPU 起止区间平均 **{shared:.3f} ms/Token**，'
                f'其中与专家 H2D 起止区间交叠 **{overlap:.3f} ms/Token**。'
                'CUDA 事件区间包含提交间隙。整段模型前向以每次 forward 的 GPU 标记为边界，'
                '正式 decode 墙钟另外包含相邻 Token 之间的工作。',
            '', f"NVML 采样峰值 **{max(number(r,'device_sample_peak') for r in prefetch)/1e9:.3f} GB**。"
                '两组使用一套 895 槽显存分配以及同一 H2D 流，完整搬运每个专家。',
            '', '[耗时分解](decode_breakdown.svg) · [逐层进度](layer_progress.svg) · [专家搬运时间线](transfer_timeline.svg)',
            '', '[正式逐题统计](requests.csv) · [逐层准确率](quality_by_layer.csv) · [诊断逐步逐层数据](step_by_layer.csv)']
    (out/'summary.md').write_text('\n'.join(tab)+'\n', encoding='utf-8')
    files = {p.name:sha_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='complete.json'}
    require(set(('decode_breakdown.svg','layer_progress.svg','transfer_timeline.svg')).issubset(files),
            'Missing requested SVG diagnostics')
    atomic_json(out/'complete.json', dict(passed=True, files=files, timing_requests=160,
        diagnostic_requests=16, decode_delta_ms=decode_gap, decode_ci95_ms=decode_ci,
        request_delta_ms=request_gap, request_ci95_ms=request_ci,
        natural_top5=top5, wrong_forced=wrong, worker_sha256=sha_file(stage/'complete.json')))
