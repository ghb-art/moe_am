"""Compare elapsed time and physical copies against the sealed two-inflight run."""
import csv
from statistics import fmean, median

from moe_am.common import atomic_json, read_json, sha_file
from moe_am.paper1600_report import paired_system
from moe_am.paper_wildchat_supervisor import budget
from paper80_optimization.report import load
from paper80_v2 import runner as two_inflight
from .runner import BASELINE, OUTPUT, RESULT

TIMES = ('request_ms', 'ms_per_token')
COPIES = ('demand_copies_per_request', 'prefetch_copies_per_request', 'total_copies_per_request')
METRICS = (*TIMES, *COPIES)


def publish():
    receipt = read_json(RESULT / 'accepted.json')
    config = read_json(RESULT / 'config.json')
    old_commit = two_inflight.OUTPUT / 'block-0000-0080' / 'commit.json'
    new_commit = OUTPUT / 'block-0000-0080' / 'commit.json'
    if (not receipt['passed'] or receipt['requests'] != 80
            or receipt['configuration_sha256'] != sha_file(RESULT / 'config.json')
            or config['baseline_acceptance_sha256'] != sha_file(BASELINE)
            or receipt['artifact']['commit_sha256'] != [sha_file(new_commit)]
            or read_json(BASELINE)['artifact']['commit_sha256'] != [sha_file(old_commit)]):
        raise ValueError('Comparison needs two committed 80-request runs')
    old, new = load(two_inflight.OUTPUT), load(OUTPUT)
    for i, (before, after) in enumerate(zip(old, new)):
        identity = ('request_id', 'category', 'decode_steps', 'generated_token_ids',
                    'stop_reason', 'native_expert_sha256')
        if any(before[key] != after[key] for key in identity):
            raise ValueError(f'Different request, generation or native route at index {i}')
        for row in (before, after):
            row[COPIES[-1]] = sum(row[key] for key in COPIES[:2])

    budget(256 << 10)
    table = RESULT / 'paired_requests.csv'
    temp = table.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        fields = ('request_id', 'category', 'decode_steps')
        writer = csv.DictWriter(stream, fieldnames=(
            *fields, 'observed_max_inflight', *(f'{key}_{cap}' for key in METRICS for cap in (2, 1))))
        writer.writeheader()
        for before, after in zip(old, new):
            row = {key: after[key] for key in fields}
            row['observed_max_inflight'] = after['prefetch_inflight']['observed_max']
            for key in METRICS:
                row.update({f'{key}_2': before[key], f'{key}_1': after[key]})
            writer.writerow(row)
    temp.replace(table)

    means = {str(cap): {key: fmean(row[key] for row in rows) for key in METRICS}
             for cap, rows in ((2, old), (1, new))}
    delta = {key: paired_system(old, new, key, block_size=1, draws=2000) for key in TIMES}
    sensitivity = {}
    for key in TIMES:
        differences = [after[key] - before[key] for before, after in zip(old, new)]
        sensitivity[key] = dict(first=differences[0], rest_mean=fmean(differences[1:]),
                                median=median(differences), faster=sum(x < 0 for x in differences))
    aggregate = dict(requests=len(new), decode_steps=sum(row['decode_steps'] for row in new),
                     native_and_prediction_events_verified=True, predictions=receipt['events'],
                     observed_max_inflight=max(row['prefetch_inflight']['observed_max'] for row in new),
                     means=means, paired_delta_1_minus_2=delta, sensitivity=sensitivity,
                     paired_csv_sha256=sha_file(table))
    atomic_json(RESULT / 'comparison.json', aggregate)

    lines = [
        '# WildChat 80 题预取在途上限对照', '',
        '两版均按同一顺序完成一轮 80 题真实推理，使用相同模型、Top-6 预测和 895 槽分层 LRU。上限 2 来自最近一次已封存的运行。', '',
        '| 在途上限 | 请求 ms | decode ms/Token | 按需复制/题 | 预取复制/题 | 总复制/题 |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for cap, values in means.items():
        lines.append('| ' + ' | '.join([cap, *(f'{values[key]:.3f}' for key in METRICS)]) + ' |')
    lines.append('')
    for key, unit in (('request_ms', 'ms/请求'), ('ms_per_token', 'ms/Token')):
        d = delta[key]
        lines.append(f'上限 1 减上限 2 为 {d["difference"]:+.3f} {unit}，'
                     f'逐题配对 95% 区间 [{d["ci_low"]:+.3f}, {d["ci_high"]:+.3f}]。'
                     f'去掉首题后的平均差值为 {sensitivity[key]["rest_mean"]:+.3f} {unit}。')
    lines += ['', f'运行中记录到的最大预取在途数为 {aggregate["observed_max_inflight"]}。'
              f'共 {aggregate["decode_steps"]:,} 个 decode 步，'
              f'{aggregate["predictions"]:,} 次实际预测与上限 2 的记录相同。生成、真实路由和最终细库核对通过。',
              '', '区间为各类别内逐题配对 bootstrap 2,000 次。两轮分时段执行，区间只描述这两轮的逐题差值。'
              '复制数来自 decode 期实际启动的专家搬运，需求点的就绪与等待时长未单独测量。', '']
    report = RESULT / 'comparison.md'
    temp = report.with_suffix('.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(report)
    return aggregate
