"""Summarize paired decode and model-stream expert-weight waits."""

from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .residual_transfer_validation80_report import paired_interval


TIMING = dict(decode_ms_per_token='完整 decode，ms/Token', request_ms='完整请求，ms',
              decode_demand_copies='按需复制，次/题', decode_prefetch_copies='预取复制，次/题',
              total_copies='总复制，次/题', tail_rank6_copies='组尾第 6 名预取，次/题')
WAITS = dict(weight_wait_ms_per_token='模型显式等权重，ms/Token',
             demand_wait_ms_per_token='其中等待按需复制，ms/Token',
             prefetch_wait_ms_per_token='其中等待已提交的预取，ms/Token')
ARMS = ('top6', 'tail5')


def compare(rows, ids, episodes, metrics):
    by_id = {arm: {r['id']: r for r in rows if r['method'] == arm} for arm in ARMS}
    if any(list(data) != ids for data in by_id.values()):
        raise ValueError('The paired comparison does not use the full fixed request order')
    means = {arm: {k: fmean(by_id[arm][rid][k] for rid in ids) for k in metrics} for arm in ARMS}
    blocks = [[{k: by_id['tail5'][rid][k] - by_id['top6'][rid][k] for k in metrics}
               for rid in episode] for episode in episodes]
    return dict(means=means, deltas={k: paired_interval(blocks, k) for k in metrics})


def read_phase(root, phase, ids, tails):
    requests, layers = [], []
    for index, rid in enumerate(ids):
        actions = [read_json(root/phase/arm/f'{index:03d}.json') for arm in ARMS]
        common = ('id', 'category', 'decode_steps', 'generated_ids', 'stop_reason', 'native_sha256',
                  'forecast_sha256', 'history')
        if actions[0]['id'] != rid or any(actions[0][k] != actions[1][k] for k in common):
            raise ValueError('The two arms no longer pair the same native and forecast events')
        for arm, raw in zip(ARMS, actions, strict=True):
            steps = raw['decode_steps']
            row = dict(id=rid, method=arm, category=raw['category'], steps=steps)
            row.update({k: raw[k] for k in TIMING if k != 'tail_rank6_copies'})
            row['tail_rank6_copies'] = sum(r['ranks'][5][0] for r in raw['transfer'] if r['layer'] in tails)
            if arm == 'tail5' and row['tail_rank6_copies']:
                raise ValueError('The reduced arm physically copied a group-tail rank-six expert')
            if phase == 'wait80':
                probe = raw['weight_wait']
                if [r['layer'] for r in probe['layers']] != list(range(1, 27)):
                    raise ValueError('The weight-wait result does not cover all routed layers')
                row.update({k: v for k, v in probe.items() if k != 'layers'})
                for kind in ('demand', 'prefetch'):
                    row[kind+'_wait_ms_per_token'] = sum(
                        r[kind+'_wait_ns'] for r in probe['layers']) / steps / 1e6
                row['weight_wait_ms_per_token'] = row['demand_wait_ms_per_token'] + row['prefetch_wait_ms_per_token']
                layers.extend(dict(id=rid, method=arm, steps=steps, **r) for r in probe['layers'])
            requests.append(row)
    return requests, layers


def report(root, cfg):
    ids, episodes, tails = cfg['heldout_ids'], cfg['episodes'], cfg['tail_layers']
    proof = read_json(root/'measurement.json')
    counts = dict(smoke=4, timing80=2*len(ids), wait80=2*len(ids))
    if (not proof['passed'] or proof['binding'] != digest(cfg)
            or proof['requests'] != 4*len(ids) or proof['counts'] != counts):
        raise ValueError('The paired 80-question timing and wait passes did not complete')
    checked_outputs(root, proof['files'])
    timing, _ = read_phase(root, 'timing80', ids, tails)
    wait, layers = read_phase(root, 'wait80', ids, tails)
    perf = compare(timing, ids, episodes, TIMING)
    stall = compare(wait, ids, episodes, WAITS)
    overlap = {arm: {k: sum(r[k] for r in wait if r['method'] == arm)
                     for k in ('tail_copies', 'tail_copies_overlapped', 'tail_rank6_copies_overlapped',
                               'demand_waits_overlapped', 'overlap_ns')} for arm in ARMS}
    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', timing)
    write_csv(out/'wait_by_request.csv', wait)
    write_csv(out/'wait_by_layer.csv', layers)
    atomic_json(out/'metrics.json', dict(timing=perf, wait=stall, overlap=overlap, counts=counts,
                peak_sample_bytes=proof['peak_sample_bytes'], worker_seconds=proof['seconds']))

    description = '、'.join(map(str, tails))
    lines = ['# 八组 Top-6 减少组尾第 6 名预取', '',
             f'第 {description} 层只搬预测前五名中的缺失专家。两组仍完整计算和核对 Top-6。',
             '八类各 10 题，按类别轮转。24 GB 显存采样目标、895 槽分层 LRU、384＋LRU64 历史和四比六检索权重。'
             '每个方法流从空状态开始，流内跨请求保留缓存。两组生成、原生路由、预测排序及细库状态与冻结参照逐请求一致。',
             '', '| 指标 | 原 Top-6 | 组尾少搬第 6 名 | 差值 [95% 区间] |', '|---|---:|---:|---:|']
    for stats, labels in ((perf, TIMING), (stall, WAITS)):
        for k, label in labels.items():
            d = stats['deltas'][k]
            lines.append(f"| {label} | {stats['means']['top6'][k]:.3f} | {stats['means']['tail5'][k]:.3f} | "
                         f"{d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] |")
    lines += ['', '完整 decode、请求和复制计数来自无额外等待探针的正式轮。等待诊断用同一批 80 题，'
                   '逆序运行两组。CUDA events 从模型流抵达权重依赖处计到该复制完成，排除已被共享分支或其他计算覆盖的搬运。'
                   '指标仅覆盖模型流上的显式权重依赖。小于或等于 4 微秒的区间忽略。'
                   '配对区间使用连续八题为块，2,000 次抽样。每组仅一次正式全流，区间描述本批固定流。',
              '', '| 等待诊断 | 组尾预取笔数 | 与按需权重等待重叠的组尾预取 | 其中第 6 名 | 涉及按需等待次数 | 重叠总 ms |',
              '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        o = overlap[arm]
        label = '原 Top-6' if arm == 'top6' else '组尾少搬第 6 名'
        lines.append(f"| {label} | {o['tail_copies']:,} | {o['tail_copies_overlapped']:,} | "
                     f"{o['tail_rank6_copies_overlapped']:,} | {o['demand_waits_overlapped']:,} | "
                     f"{o['overlap_ns']/1e6:.3f} |")
    lines += ['', '重叠在同设备 CUDA 时间轴上计算，每笔预取只计一次。可实现的净时间收益以配对实测为准。', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir() if p.is_file()}
