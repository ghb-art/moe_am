"""Validate the real Qwen decode benchmark and compare its transfer paths."""

import csv
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from . import qwen36_decode_opt as campaign, qwen36_prefill_opt_report as before
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind


LOAD = rebind(before.baseline.load, base=SimpleNamespace(ROOT=campaign.ROOT))
REVIEW = rebind(before.review_confirmation_exit, campaign=campaign)
LABELS = dict(staged='逐笔打包', direct='权重直传', batch='权重直传＋按需批量提交',
              previous='Prefill 优化版', mixtral='Mixtral Offloading')


def statistics(rows, setup, proof):
    steps = sum(row['decode_steps'] for row in rows)
    item = before.metrics(rows, setup, proof)
    fields = {'demand': 'decode_demand_copies', 'prefetch': 'decode_prefetch_copies'}
    for name, field in fields.items():
        item[name+'_copies_token'] = sum(row[field] for row in rows)/steps
    ready = [row['cpu_ready_ms'] for row in rows if row.get('cpu_ready_ms') is not None]
    item['prediction_ready_ms'] = fmean(ready) if ready else None
    return item


def screen_data(setup, proof):
    root = campaign.ROOT/'confirm'
    folder = Path(proof['results'])/'screen'
    checked_outputs(root, setup['screen_files'])
    cfg = read_json(root/'config.json')
    by_arm, smokes = {}, {}
    for name in campaign.ORDER:
        records = [read_json(folder/name/'timing'/f'{i:03d}.json')
                   for i in range(1, len(cfg['screen_ids'])+1)]
        if [row['id'] for row in records] != cfg['screen_ids']:
            raise ValueError('Qwen decode screen request order changed')
        by_arm[name] = records
        smokes[name] = [read_json(folder/name/f'smoke_{i}.json') for i in range(len(cfg['smoke']))]
    expected = len(by_arm)*(len(cfg['screen_ids'])+len(cfg['smoke']))
    if len(setup['screen_files']) != expected:
        raise ValueError('Incomplete Qwen screening receipt')
    keys = (*before.NATIVE, 'prediction_sha256', 'prefill_gate_sha256', 'prefill_moe_sha256', 'decode_moe_sha256')
    for name in by_arm:
        before.require_same(by_arm[name], by_arm['staged'], (*before.NATIVE, 'prediction_sha256', 'layers'))
        before.require_same(smokes[name], smokes['staged'], keys)
    before.require_same(before.smoke(proof), smokes['staged'], keys)
    actual = {name: campaign.latency(rows) for name, rows in by_arm.items()}
    if setup['screen'] != actual or setup['selected_decode'] != min(actual, key=lambda name: actual[name]['decode_ms_token']):
        raise ValueError('Qwen decode confirmation differs from the screened mode')
    return by_arm


def table_rows(items):
    lines = ['| 方法 | TTFT ms | Decode ms/Token | 完整请求秒 | 按需搬运/Token | 预取搬运/Token |',
             '|---|---:|---:|---:|---:|---:|']
    for name, item in items.items():
        lines.append(f"| {LABELS[name]} | {item['ttft_ms']:.2f} | {item['decode_ms_token']:.3f} | "
                     f"{item['request_seconds']:.3f} | {item['demand_copies_token']:.2f} | "
                     f"{item['prefetch_copies_token']:.2f} |")
    return lines


def report():
    campaign.budget(2 << 20)
    ids = [row['id'] for row in campaign.requests('confirm')]
    rows, setup, proof = LOAD('confirm', ids) or REVIEW(ids)
    original, original_setup, original_proof = before.run_data('confirm')
    mixtral, mixtral_setup, mixtral_proof = before.baseline.load('mixtral', ids)
    before.require_same(rows, original, (*before.NATIVE, 'layers', 'recall', 'exact', 'prediction_sha256'))
    before.require_same(rows, mixtral, before.NATIVE)
    if setup['slots'] != original_setup['slots'] or setup['host_pinned_total_bytes'] != original_setup['host_pinned_total_bytes']:
        raise ValueError('The Qwen decode comparison changed expert capacity or pinned storage')
    modes = screen_data(setup, proof)
    chosen = setup['selected_decode']
    screen = {name: statistics(modes[name], setup, proof) for name in campaign.MODES}
    full = {'previous': statistics(original, original_setup, original_proof),
            chosen: statistics(rows, setup, proof), 'mixtral': statistics(mixtral, mixtral_setup, mixtral_proof)}
    compared = {'previous': before.differences(rows, original), 'mixtral': before.differences(rows, mixtral)}
    paired_screen = {name: before.differences(items, modes['staged']) for name, items in modes.items() if name != 'staged'}
    batch_delta = before.differences(modes['batch'], modes['direct'])
    lines = ['# Qwen3.6 Decode 专家搬运优化 · 24 GB', '',
             '原 Qwen 路径在缓存锁内将每个专家的权重复制到 pinned 暂存区，再提交 GPU 复制。'
             '此前 Prefill 已直传。此次 Decode 复用启动时固定的原权重，两路投影分别直传到原专家槽。'
             '批量版在真实 Gate 给出完整专家集合时连续提交全部缺失项。'
             '原来的专家顺序、Graph、BF16 累加和残差预测继续使用。', '',
             'DeepSeek 的 13 GB 对照给我们的方法分配了 428 槽，Mixtral 使用 260 个驻留槽和 4 个交换槽。'
             'Qwen 的 24 GB 对照分别使用 2,400 和 2,364 槽。DeepSeek 的原生缓存已使用固定主存直传。'
             '历史延迟差异同时包含缓存容量和搬运实现的影响。'
             ' [DeepSeek 实测](/opt/moe/data/results/deepseek_six_method_ttft_80_v2/report/summary.md)', '',
             '## 同一进程内的 16 题对照', '',
             *table_rows(screen), '',
             '每个版本先用相同的两道短测核对完整 Prefill 和 Decode 专家输出，再从一致的缓存状态开始正式流。'
             '预测排序、生成、停止原因和原生路由均一致。']
    for name, pair in paired_screen.items():
        lo, hi = pair['decode_ci95']
        lines.append(f"{LABELS[name]}较逐笔打包的 Decode 差为 {pair['decode_delta']:+.3f} ms/Token，"
                     f"请求配对区间 [{lo:+.3f}, {hi:+.3f}]。")
    lo, hi = batch_delta['decode_ci95']
    lines.append(f"批量提交在直传基础上的 Decode 差为 {batch_delta['decode_delta']:+.3f} ms/Token，"
                 f"95% 配对区间 [{lo:+.3f}, {hi:+.3f}]。")
    lines += ['', '## 同序 80 题确认', '', *table_rows(full), '']
    for name, pair in compared.items():
        lo, hi = pair['decode_ci95']
        lines.append(f"相对 {LABELS[name]} 的 Decode 差为 {pair['decode_delta']:+.3f} ms/Token，"
                     f"95% 配对区间 [{lo:+.3f}, {hi:+.3f}]。")
    m = full[chosen]
    lines += ['', f"80 题生成、原生路由及预测排序一致，Recall@8 为 {m['recall']:.2f}%，"
                  f"完整 Top-8 为 {m['exact']:.2f}%。显存采样峰值 {m['sampled_gpu_bytes']/1e9:.3f} GB，"
                  f"固定主存 {m['pinned_bytes']/2**30:.2f} GiB。初始化 {m['initialization_seconds']:.2f} 秒单列。",
              '', '两个 80 题参照来自已验收的独立运行时段。复制数按专家权重计，单笔直传包含两路投影。']
    result = dict(chosen=chosen, screen_order=campaign.ORDER, screen=screen, paired_screen=paired_screen,
                  batch_relative_to_direct=batch_delta,
                  confirmation=full, paired=compared, native_matches=len(ids), prediction_matches=len(ids),
                  bootstrap_seed=17, bootstrap_repetitions=2000, worker_sha256=sha_file(campaign.ROOT/'confirm/timing.json'))
    review = campaign.ROOT/'exit_review.json'
    if review.is_file():
        result['exit_review_sha256'] = sha_file(review)
        lines += ['', '控制器有收尾许可告警。已核对完成回执、同一容器正常退出和 GPU 释放。']
    details = [dict(id=r['id'], category=r['category'], steps=r['decode_steps'],
                    decode_ms=r['decode_ms'], previous_decode_ms=p['decode_ms'], mixtral_decode_ms=q['decode_ms'],
                    ttft_ms=r['ttft_ms'], previous_ttft_ms=p['ttft_ms'], mixtral_ttft_ms=q['ttft_ms'],
                    demand_copies=r['decode_demand_copies'], prefetch_copies=r['decode_prefetch_copies'])
               for r, p, q in zip(rows, original, mixtral, strict=True)]
    with (campaign.ROOT/'by_request.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    atomic_json(campaign.ROOT/'metrics.json', result)
    path = campaign.ROOT/'summary.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path
