"""Paired readback for the optimized WildChat 80-request real decode trial."""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from moe_am.common import atomic_json, read_json, sha_file
from moe_am.paper1600_report import paired_system
from moe_am.paper_wildchat_events import unpack
from moe_am.paper_wildchat_supervisor import ROOT, budget

TEST = ROOT / 'paper80_opt_v1'
STREAMS = ROOT / 'system' / 'repeat80'
MEASURES = ('request_ms', 'ms_per_token', 'prefill_ms', 'tail_drain_ms', 'core_ms_per_call',
            'ready_ms_per_call', 'demand_copies_per_request', 'prefetch_copies_per_request')


def load(folder):
    block = folder / 'block-0000-0080'
    commit = read_json(block / 'commit.json')
    if commit['end'] != 80 or commit['start'] != 0:
        raise ValueError(f'Incomplete 80-request block at {folder}')
    records = []
    for i in range(80):
        rel = f'requests/{i:04d}/summary.json'
        if commit['files'][rel] != sha_file(block / rel):
            raise ValueError(f'Changed request summary at {block / rel}')
        row = read_json(block / rel)
        layer = row['layers'].values()
        n = sum(x['predictions'] for x in layer)
        copies = {key + '_per_request': sum(x[key] for x in layer)
                  for key in ('prefetch_copies', 'demand_copies')}
        records.append(dict(row, **copies,
                            core_ms_per_call=sum(x['prediction_core_ns'] for x in layer) / n / 1e6 if n else None,
                            ready_ms_per_call=sum(x['enqueue_to_ready_ns'] for x in layer) / n / 1e6 if n else None,
                            ms_per_token=row['decode_ms'] / row['decode_steps'] if row['decode_steps'] else None))
    return records


def mean(values):
    valid = [v for v in values if v is not None]
    return statistics.fmean(valid) if valid else None


def reference(arm):
    rounds = []
    for i in (1, 2, 3):
        receipt = read_json(ROOT / 'owners' / f'repeat_r{i}_{arm}.json')
        folder = STREAMS / f'repeat_round_{i:02d}' / arm
        if (receipt['completed_request_count'] != 80 or receipt['stream_directory'] != str(folder)
                or sha_file(folder / 'block-0000-0080' / 'commit.json') != receipt['artifact']['commit_sha256'][0]):
            raise ValueError('Reference owner mismatch')
        rounds.append(load(folder))
    rows = []
    for triplet in zip(*rounds):
        first = triplet[0]
        if not all(r['request_id'] == first['request_id'] for r in triplet):
            raise ValueError('Baseline rounds changed order')
        rows.append(dict(first, **{k: mean([r[k] for r in triplet]) for k in MEASURES}))
    return rows


def fine_checkpoint(block):
    directory = block / 'checkpoint'
    bank = read_json(directory / 'checkpoint.json')
    payload = directory / bank['payload_name']
    digest = bank['payload_sha256']
    if payload.name != f'fine-{digest}.npz' or payload.parent != directory or sha_file(payload) != digest:
        raise ValueError(f'Invalid fine-bank payload at {directory}')
    fine = bank['fine']
    for slot in fine['slots']:
        ref = slot['source_ref']
        if Path(ref['trace_path']) != payload or ref['trace_sha256'] != digest:
            raise ValueError(f'Incorrect fine-bank source reference at {directory}')
        # Each run owns its own copy. Compare its identity independently of
        # the run directory, after verifying the bytes and every source path.
        ref['trace_path'] = payload.name
    return digest, fine, bank['completed_requests']


def verify_outputs(folder, rows, baseline):
    old = STREAMS / 'repeat_round_01' / 'local' / 'block-0000-0080'
    new = folder / 'block-0000-0080'
    if fine_checkpoint(old) != fine_checkpoint(new):
        raise ValueError('End-of-stream fine bank, LRU order or committed values changed')
    quality = defaultdict(list)
    event_count = 0
    for i, (row, ref) in enumerate(zip(rows, baseline)):
        names = ('request_id','document_group','category','decode_steps','generated_token_ids','stop_reason','native_expert_sha256')
        if any(row[k] != ref[k] for k in names):
            raise ValueError(f'Native generation or request identity changed at {i}')
        rel = f'requests/{i:04d}/predictions.pwc'
        blob = (new / rel).read_bytes()
        if (old / rel).read_bytes() != blob:
            raise ValueError(f'Prediction ledger differs at request {i}')
        rid, cat, events = unpack(blob)
        if rid != row['request_id'] or len(events) != 26 * row['decode_steps']:
            raise ValueError('Incomplete prediction ledger')
        event_count += len(events)
        main = [e for e in events if e['decode_step'] > 0]
        if main:
            quality[cat].append([mean([e[k] for e in main]) for k in ('recall_at_6','exact_match')])
    return dict(all_events=event_count, primary_valid_requests=sum(map(len,quality.values())),
                recall_at_6=mean([mean([r[0] for r in group]) for group in quality.values()]),
                exact_top6=mean([mean([r[1] for r in group]) for group in quality.values()]),
                fine_checkpoint_and_predicted_events_equal=True)


def publish():
    acceptance = TEST / 'accepted.json'
    read_json(acceptance)
    folder = STREAMS / 'paper80_opt_v1_optimized' / 'local'
    rows = load(folder)
    local, demand = reference('local'), reference('demand')
    quality = verify_outputs(folder, rows, local)
    data = {'previous_local':local, 'optimized_local':rows, 'demand_lru':demand}
    if Counter(r['category'] for r in rows) != Counter({r['category']:10 for r in rows}) or len({r['category'] for r in rows}) != 8:
        raise ValueError('Unexpected category counts')
    means = {arm:{k:mean([r[k] for r in stream]) for k in MEASURES} for arm,stream in data.items()}
    deltas = {arm:{k:paired_system(stream,rows,k,block_size=1,draws=2000,seed=17)
                   for k in ('request_ms','ms_per_token')} for arm,stream in (('previous_local',local),('demand_lru',demand))}
    result = dict(accepted_sha256=sha_file(acceptance), requests=80, previous_rounds=3, optimized_rounds=1,
                  report_source_sha256=sha_file(Path(__file__)), decode_steps=sum(r['decode_steps'] for r in rows),
                  quality=quality, means=means, optimized_minus_reference=deltas)
    budget(256 << 10)
    path = TEST/'paired_requests.csv'
    csv_tmp = path.with_suffix('.csv.tmp')
    with csv_tmp.open('w', newline='', encoding='utf-8') as out:
        fields = ('request_id','category','decode_steps','method','rounds',*MEASURES)
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for i in range(len(rows)):
            for arm,stream in data.items():
                entry = stream[i]
                writer.writerow({k:entry[k] for k in ('request_id','category','decode_steps',*MEASURES)}
                                | dict(method=arm,rounds=1 if arm=='optimized_local' else 3))
    csv_tmp.replace(path)
    result['paired_csv_sha256'] = sha_file(path)
    atomic_json(TEST/'comparison.json', result)
    labels = {'previous_local':'旧版局部预测','optimized_local':'优化局部预测','demand_lru':'按需 LRU'}
    lines = ['# WildChat 80 题真实推理对照','',
             '使用相同的固定请求顺序。旧版及按需 LRU 取此前三轮逐题均值，优化版单独实跑一轮。各组使用 895 个专家槽。','',
             '| 方法 | 完整请求 ms | decode ms/Token | CPU 核心 ms/次 | 入队至 ID ms/次 | 按需复制/题 | 预取复制/题 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm in data:
        cols=[means[arm][k] for k in ('request_ms','ms_per_token','core_ms_per_call','ready_ms_per_call','demand_copies_per_request','prefetch_copies_per_request')]
        lines.append('| '+' | '.join([labels[arm]]+[f'{v:.3f}' if v is not None else '—' for v in cols])+' |')
    lines += ['',f"逐事件核对通过，共 {quality['all_events']:,} 次。主集排除首个 decode，Recall@6 为 {quality['recall_at_6']:.2%}，完整集合命中率为 {quality['exact_top6']:.2%}。最终细库内容和 LRU 顺序一致。",'']
    for arm,d in deltas.items():
        for k,unit in (('request_ms','ms/请求'),('ms_per_token','ms/decode Token')):
            stat=d[k]
            lines.append(f"优化版相对{labels[arm]}的差值为 {stat['difference']:+.3f} {unit}，请求级配对 95% 区间 [{stat['ci_low']:+.3f}, {stat['ci_high']:+.3f}]。")
    lines += ['', '每题先用 decode 墙钟除以其实际 decode 步数，随后按请求等权平均。各类别内按整请求重采样 2,000 次，seed 17。单轮新测也会受测试时段影响。',
              '复制次数取自真实搬运记录。单个副本在需求点是否就绪、是否被使用，需要额外的生命周期观测，本轮计时未测。各题配对数字见 paired_requests.csv。','']
    tmp=TEST/'comparison.md.tmp'
    tmp.write_text('\n'.join(lines),encoding='utf-8')
    tmp.replace(TEST/'comparison.md')
    return result


if __name__ == '__main__':
    print(json.dumps(publish(),ensure_ascii=False,indent=2))
