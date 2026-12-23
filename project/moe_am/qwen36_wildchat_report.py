"""Read accepted Qwen request receipts and report paired WildChat endpoints."""

import csv
from pathlib import Path
import random
from statistics import fmean

from . import qwen36_wildchat_24g as base
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file


DETAILS = {
    'ours': '使用 Qwen 的 40 层拓扑和 Top-8 路由。第 0、1 层按需，其余按 10 组预测。粗库 384 条来自 45 道独立的 Qwen GSM8K 轨迹，细库为 LRU64。预测 Top-8，组尾最多预取前 3 名，其他目标层最多前 4 名。作者 C++ 派发器处理真实专家计算。',
    'finemoe': '沿用此前 DeepSeek 对照的作者激活图、CPU 后台预测器及全局缓存策略。Qwen 端复用 2,400 槽的原生派发器。',
    'dali': '基于 DALI 论文分配与换入算法的 BF16 移植。用 Qwen 真实归一化状态标定层间修正，并在 CPU 和 GPU 间分派专家。',
    'fate': '沿用作者 ARC、P75 筛选、INT4 专家权重和 Prefill INT2 路径。该组的生成和原生路由可以因量化发生变化。',
    'infinity': '作者 Qwen3.5 MoE 接口、激活矩阵与 C++ 专家调度。复用 DeepSeek 对照的作者 LFU、只在解码时执行 EAM，并取消对全部候选的驻留锁定。直接映射 Qwen3.6 检查点，短测与正式计时使用独立进程。',
    'mixtral': '使用作者 ExpertCache、逐层 LRU 和四个交换缓冲。Qwen 保留 BF16，换入时也执行一次作者实现的 GPU 到 CPU 权重交换。',
}


def load(method, ids):
    folder = base.ROOT/method
    target = folder/'timing.json'
    if not target.exists():
        return None
    stamp = sha_file(target)
    owners = [read_json(path) for path in (base.ROOT/'owners').glob(f'qw36-{method}-timing-*.json')]
    owner = [row for row in owners if row['sha256'] == stamp]
    if not owner:
        return None
    proof = read_json(target)
    if len(owner) != 1 or not proof['passed'] or proof['requests'] != len(ids):
        raise ValueError(f'{method}: conflicting Qwen worker receipts')
    attempt = Path(owner[0]['attempt'])
    terminal, release = (attempt/x for x in ('terminal.json', 'release.json'))
    if (sha_file(terminal) != owner[0]['terminal_sha256'] or sha_file(release) != owner[0]['release_sha256']
            or read_json(terminal)['ExitCode'] != 0 or read_json(terminal)['OOMKilled']
            or not read_json(release)['gpu_release']['verified']):
        raise ValueError(f'{method}: invalid Qwen process release')
    checked_outputs(folder, proof['files'])
    path = Path(proof['results'])
    rows = [read_json(path/'timing'/f'{i+1:03d}.json') for i in range(len(ids))]
    if [r['id'] for r in rows] != ids or proof['peak_sample_bytes'] > 24_000_000_000:
        raise ValueError(f'{method}: misaligned requests or exceeded GPU limit')
    setup = read_json(path/'setup.json')
    return rows, setup, proof


def interval(samples, f):
    values = sorted(f(index) for index in samples)
    return [values[int(len(values)*.025)], values[int(len(values)*.975)-1]]


def report():
    base.budget(1 << 20)
    destination = base.ROOT/'report'
    destination.mkdir(exist_ok=True)
    prompts = base.requests()
    ids = [row['id'] for row in prompts]
    methods = {method: result for method in base.METHODS if (result := load(method, ids)) is not None}
    randomizer = random.Random(17)
    picks = [[randomizer.randrange(len(ids)) for _ in ids] for _ in range(2000)]
    ours = methods['ours'][0] if 'ours' in methods else None
    summary, paired, detail = [], {}, []
    for method, (rows, setup, proof) in methods.items():
        steps = [r['decode_steps'] for r in rows]
        elapsed = [r['decode_ms'] for r in rows]
        request = [r['request_ms'] for r in rows]
        output = [len(r['generated_ids']) for r in rows]
        elapsed_per_step = sum(elapsed) / sum(steps)
        item = dict(method=method, requests=len(rows), decode_steps=sum(steps), generated_tokens=sum(output),
                    decode_ms_token=elapsed_per_step, decode_token_s=1000/elapsed_per_step,
                    request_token_s=1000*sum(output)/sum(request), request_ms=fmean(request),
                    ttft_ms=fmean(r['ttft_ms'] for r in rows),
                    mean_request_decode_ms_token=fmean(t/n for t,n in zip(elapsed, steps, strict=True) if n),
                    mean_tpot_ms=fmean(r['tpot_ms'] for r in rows if r['tpot_ms'] is not None),
                    prefill_ms=fmean(r['native_prefill_ms'] for r in rows),
                    decode_ci95=interval(picks, lambda indices: sum(elapsed[i] for i in indices)
                                           /sum(steps[i] for i in indices)),
                    gpu_peak_bytes=proof['peak_sample_bytes'],
                    decode_peak_reserved_bytes=max(r['gpu_peak_reserved_bytes'] for r in rows),
                    setup_seconds=setup.get('initialized_seconds'), tail_ms=fmean(r['tail_ms'] for r in rows),
                    input_length_range=[min(len(r['input_ids']) for r in rows), max(len(r['input_ids']) for r in rows)],
                    engine=setup['engine'])
        if method == 'fate' and 'gpu_runtime_reserve_bytes' in setup:
            item.update(expert_slots=setup['slots'], gpu_runtime_reserve_bytes=setup['gpu_runtime_reserve_bytes'])
        if all('decode_demand_copies' in r for r in rows):
            item.update(demand_per_request=fmean(r['decode_demand_copies'] for r in rows),
                        prefetch_per_request=fmean(r['decode_prefetch_copies'] for r in rows))
        else:
            item['expert_h2d_per_request'] = fmean(r['expert_h2d_decode_copies'] for r in rows)
        recall = [r['recall'] for r in rows if r.get('recall') is not None]
        if recall:
            item.update(recall_at_8=fmean(recall), exact_top8=fmean(r['exact'] for r in rows if r.get('exact') is not None),
                        cpu_id_ready_ms=fmean(r['cpu_ready_ms'] for r in rows if r.get('cpu_ready_ms') is not None))
        if ours is not None:
            if [r['input_ids'] for r in rows] != [r['input_ids'] for r in ours]:
                raise ValueError(f'{method}: Qwen used different tokenized input IDs')
            w = [r['decode_steps'] for r in ours]
            t = [r['decode_ms'] for r in ours]
            generated = sum(r['generated_ids'] == s['generated_ids'] and r['stop_reason'] == s['stop_reason']
                            for r, s in zip(rows, ours, strict=True))
            native = sum(r['native_sha256'] == s['native_sha256'] for r, s in zip(rows, ours, strict=True))
            item.update(generation_equal=generated, route_equal=native)
            if method != 'ours':
                def delta(index):
                    return sum(t[i] for i in index)/sum(w[i] for i in index) - sum(elapsed[i] for i in index)/sum(steps[i] for i in index)
                paired[method] = dict(ours_minus_baseline_ms_token=delta(range(len(rows))),
                                      ci95=interval(picks, delta), generation_equal=generated, route_equal=native)
        summary.append(item)
        for row in rows:
            detail.append(dict(method=method, id=row['id'], category=row['category'], decode_steps=row['decode_steps'],
                               generated_tokens=len(row['generated_ids']), request_ms=row['request_ms'],
                               decode_ms=row['decode_ms'], tpot_ms=row['tpot_ms'], ttft_ms=row['ttft_ms'],
                               prefill_ms=row['native_prefill_ms'], tail_ms=row['tail_ms'], stop_reason=row['stop_reason']))
    atomic_json(destination/'metrics.json', dict(methods=summary, paired=paired, passed=len(summary)==len(base.METHODS),
                                               bootstrap_repetitions=2000, bootstrap_seed=17))
    if detail:
        with (destination/'requests.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
            writer.writeheader()
            writer.writerows(detail)
    lines = ['# Qwen3.6-35B-A3B · 24 GB · WildChat 80', '',
             '使用相同提示词和固定顺序。每种方法在 L20 上独立运行一轮，batch size 为 1，greedy 最多生成 65 个新 Token，保留自然 EOS。整卡采样显存目标为 24 GB。', '',
             '| 方法 | 请求 | Decode ms/Token ↓ | Decode Token/s ↑ | 完整请求 Token/s ↑ | 请求秒数 ↓ | Prefill ms ↓ | TTFT ms ↓ | 显存峰值 GB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    results = {m['method']: m for m in summary}
    for method in base.METHODS:
        if method not in results:
            lines.append(f'| {base.NAMES[method]} | 待验收 | — | — | — | — | — | — | — |')
            continue
        m = results[method]
        lines.append(f"| {base.NAMES[method]} | {m['requests']} | {m['decode_ms_token']:.3f} | "
                     f"{m['decode_token_s']:.2f} | {m['request_token_s']:.2f} | {m['request_ms']/1000:.3f} | "
                     f"{m['prefill_ms']:.2f} | {m['ttft_ms']:.2f} | {m['gpu_peak_bytes']/1e9:.3f} |")
    lines += ['', 'Decode 使用总单 Token 前向时间除以实际步数。完整请求吞吐包含分词、Prefill、生成和尾部排空。']
    if 'ours' in results:
        r = results['ours']
        if 'recall_at_8' in r:
            lines += ['', f"本方法 Recall@8 为 {r['recall_at_8']:.2f}%，完整 Top-8 命中率为 {r['exact_top8']:.2f}%，"
                      f"按请求等权，主集排除首个 Decode。"]
    if paired:
        lines += ['', '| 对照 | 本方法减对照 ms/Token | 95% 配对区间 | 生成及停止一致 | 路由一致 |',
                  '|---|---:|---:|---:|---:|']
    for method, item in paired.items():
        low, high = item['ci95']
        lines.append(f"| {base.NAMES[method]} | {item['ours_minus_baseline_ms_token']:+.3f} | [{low:+.3f}, {high:+.3f}] | "
                     f"{item['generation_equal']}/{len(ids)} | {item['route_equal']}/{len(ids)} |")
    lines += ['', '配对区间使用 2,000 次请求级重采样，描述这批请求在本轮固定缓存上下文中的差异。', '', '## 实现口径', '']
    lines += [f'- **{base.NAMES[method]}**　{DETAILS[method]}' for method in base.METHODS]
    if (fate := results.get('fate')) and 'gpu_runtime_reserve_bytes' in fate:
        lines += ['', f"Fate 正式轮使用 {fate['expert_slots']:,} 个 INT4 专家槽，为反量化、KV 缓存和预取工作区"
                  f"预留 {fate['gpu_runtime_reserve_bytes']/1e9:g} GB 的分配器空间。"]
    (destination/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return destination/'summary.md'


if __name__ == '__main__':
    print(report())
