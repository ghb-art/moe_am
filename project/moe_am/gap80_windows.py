"""Offline signed deadline margins and outstanding previous-layer demand on the recorded H2D stream."""
import argparse
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_analysis import _quantile

ROOT = Path('/opt/moe/data/results/deepseek_wildchat_h2d_gap80_v1')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def paired_bounds():
    return array('q'), array('q')


def point_status(rows, when, kind):
    """Three-valued existential predicate; a positive requires at least one certain copy."""
    maybe = False
    for c in rows:
        sl, sh, el, eh = (c[k] for k in ('start_lo_ns', 'start_hi_ns', 'end_lo_ns', 'end_hi_ns'))
        start_possible = min(c['submit_ns'], sl)
        start_certain = min(c['submitted_ns'], sh)
        if kind == 'running':
            lower_start, upper_start, lower_end, upper_end = sl, sh, el, eh
        elif kind == 'outstanding':
            lower_start, upper_start, lower_end, upper_end = start_possible, start_certain, el, eh
        elif kind == 'queued_before_start':
            lower_start, upper_start, lower_end, upper_end = c['submit_ns'], c['submitted_ns'], sl, sh
        else:
            raise ValueError(kind)
        if upper_start <= when < lower_end:
            return 'yes'
        if lower_start <= when < upper_end:
            maybe = True
    return 'uncertain' if maybe else 'no'


def remaining_class(first, gate, typical, valid):
    if first is None:
        return 'first_not_issued'
    if not valid or not typical:
        return 'clock_or_reference_unknown'
    low = gate - first['end_hi_ns']
    high = gate - first['end_lo_ns']
    if high <= 0:
        return 'first_finished_at_or_after_cutoff'
    if low > 0 and high < typical:
        return 'first_finished_before_but_less_than_median'
    if low >= typical:
        return 'at_least_one_median_copy_wall_time'
    return 'boundary_uncertain'


def union_duration(intervals):
    total, last = 0, -1
    for start, end in sorted(intervals):
        total += max(0, end-max(start, last))
        last = max(last, end)
    return total


def prior_queue_window(first, earlier, end_hi):
    """Time already occupied by past native H2D between CPU return and the first GPU start."""
    submit = first['submitted_ns']
    low, high = first['start_lo_ns'], first['start_hi_ns']
    possible, certain = [], []
    # The final markers belong to a single ordered CUDA stream. Sorting by
    # end upper bound makes it cheap to skip transfers that already finished.
    for i in range(bisect_right(end_hi, submit), len(earlier)):
        c = earlier[i]
        if c['copy_id'] >= first['copy_id'] or c['layer'] >= first['layer']:
            continue
        possible.append((max(submit,c['start_lo_ns']), min(high,c['end_hi_ns'])))
        certain.append((max(submit,c['start_hi_ns']), min(low,c['end_lo_ns'])))
    wl, wh = max(0,low-submit), max(0,high-submit)
    pl, ph = union_duration(certain), union_duration(possible)
    need(pl <= wl and pl <= ph <= wh, 'Previous-layer overlap outside the calibrated wait')
    return wl, wh, pl, ph


def add_value(stats, name, left, right):
    if left is None or right is None:
        return
    need(left <= right, 'Invalid calibrated timing bounds')
    a, b = stats[name]
    a.append(left)
    b.append(right)


def quantiles(pair):
    a, b = map(sorted, pair)
    if not a:
        return {'n': 0}
    out = dict(n=len(a), mean_lo_ms=sum(a)/len(a)/1e6, mean_hi_ms=sum(b)/len(b)/1e6)
    for name, q in [('p05', .05), ('p50', .5), ('p95', .95)]:
        out[name+'_lo_ms'] = _quantile(a, q)/1e6
        out[name+'_hi_ms'] = _quantile(b, q)/1e6
    out['definitely_positive'] = sum(x > 0 for x in a)
    out['definitely_nonpositive'] = sum(x <= 0 for x in b)
    out['boundary_uncertain'] = len(a) - out['definitely_positive'] - out['definitely_nonpositive']
    return out


def analyze(payload, official):
    forecasts = sorted(payload['forecasts'], key=lambda f: f['ready_ns'] or 0)
    valid = official['clock_valid']
    median = official['copy_median_ns']
    copies = [x for x in payload['copies'] if x['phase']=='decode']
    pref = {(x['origin_step'], x['origin_layer'], x['expert']): x for x in copies if x['kind']=='prefetch'}
    need(len(copies) == official['decode_copies'] and len(pref) == official['decode_prefetch_copies'],
         'Physical copy totals differ from sealed diagnostic')
    demand = sorted((x for x in copies if x['kind']=='demand'),
                    key=lambda x: min(x['submit_ns'], x['start_lo_ns'])) if valid else []
    past_by_step = defaultdict(list)
    for c in demand:
        past_by_step[c['step']].append(c)
    end_hi = {}
    for step, history in past_by_step.items():
        history.sort(key=lambda c: c['end_hi_ns'])
        end_hi[step] = [c['end_hi_ns'] for c in history]
    active, pos = [], 0
    stats, prior = defaultdict(paired_bounds), Counter()
    counts, remaining = Counter(), Counter()
    for f in forecasts:
        counts['all'] += 1
        ready, cutoff, s, l = f['ready_ns'], f['cutoff_ns'], f['step'], f['layer']
        if not isinstance(ready, int) or not isinstance(cutoff, int):
            counts['unknown_deadline'] += 1
            continue
        add_value(stats, 'gate_minus_id_ready', cutoff-ready, cutoff-ready)
        nids = f['native_ids_ns']
        add_value(stats, 'native_id_delivery_minus_prediction', nids-ready, nids-ready)
        on_time = ready < cutoff
        counts['on_time'] += int(on_time)
        if valid:
            active = [c for c in active if c['end_hi_ns'] > ready]
            while pos < len(demand) and min(demand[pos]['submit_ns'], demand[pos]['start_lo_ns']) <= ready:
                if demand[pos]['end_hi_ns'] > ready:
                    active.append(demand[pos])
                pos += 1
        for depth in ('all_prior_layers', 'immediately_previous'):
            earlier = [c for c in active if c['step']==s and c['layer'] < l
                       and (depth=='all_prior_layers' or c['layer']==l-1)]
            for k in ('running', 'outstanding', 'queued_before_start'):
                status = point_status(earlier, ready, k) if valid else 'uncertain'
                prior[depth, 'all', k, status] += 1
                if on_time:
                    prior[depth, 'on_time', k, status] += 1
        missing = f['missing_ids']
        if not (on_time and f['ingest_ns'] is not None and f['ingest_ns'] < cutoff and missing):
            continue
        counts['at_least_one_missing'] += 1
        c = pref.get((s, l, missing[0]))
        if c is not None:
            counts['first_issued'] += 1
            for name, time_ns in [('gate_minus_first_submit_entry', c['submit_ns']),
                                  ('gate_minus_first_submit_return', c['submitted_ns'])]:
                add_value(stats, name, cutoff-time_ns, cutoff-time_ns)
            if valid:
                add_value(stats, 'gate_minus_first_gpu_start', cutoff-c['start_hi_ns'], cutoff-c['start_lo_ns'])
                add_value(stats, 'gate_minus_first_gpu_finish', cutoff-c['end_hi_ns'], cutoff-c['end_lo_ns'])
                add_value(stats, 'first_gpu_start_minus_submit_return',
                          c['start_lo_ns']-c['submitted_ns'], c['start_hi_ns']-c['submitted_ns'])
                duration = round(c['gpu_ms']*1e6)
                add_value(stats, 'first_gpu_duration', duration, duration)
                wl, wh, pl, ph = prior_queue_window(c, past_by_step[s], end_hi.get(s, ()))
                for field, value in [('queue_wait_lo_ns',wl),('queue_wait_hi_ns',wh),
                                     ('prior_overlap_lo_ns',pl),('prior_overlap_hi_ns',ph)]:
                    counts[field] += value
        if len(missing)>=2:
            counts['at_least_two_missing'] += 1
            if (s, l, missing[1]) not in pref:
                remaining[remaining_class(c, cutoff, median, valid)] += 1
    ref = Counter(official['counts'])
    need((counts['all'], counts['on_time'], counts['at_least_two_missing'], sum(remaining.values())) ==
         (ref['targets'], ref['id_before_cutoff'], ref['two_observed_missing'],
          ref['two_observed_missing']-ref['second_physically_issued']), 'Forecast or second-copy counts differ')
    need(remaining['first_not_issued']==ref['outcome_first_not_issued'] and
         sum(remaining.values()) - remaining['first_not_issued'] - remaining['clock_or_reference_unknown']
         == ref['measured_second_absent_after_first'], 'First-copy population does not match official summary')
    return stats, prior, counts, remaining


def output_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def run(root, check_first):
    from .gap80_control import budget
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    root = Path(root)
    cfg = read_json(root/'config.json')
    need(sha_file(cfg['inputs'])==cfg['input_sha256'], 'Input SHA changed')
    cohort = [json.loads(line) for line in Path(cfg['inputs']).read_text().splitlines()]
    paths = sorted((root/'system/repeat80/gap_diagnostic/local').glob('block-*/commit.json'))
    if not check_first:
        done = read_json(root/'complete.json')
        need(done['passed'] and done['completed']==80 and
             sha_file(root/'diagnostic/complete.json') == done['diagnostic_sha256'] and
             sha_file(root/'report/summary.md') == done['report_sha256'], 'Incomplete or unbound main result')
        ledger = read_json(root/'diagnostic/complete.json')['ledger']
        need(len(paths)==len(ledger)==16, 'Incomplete block manifest')
    n = 0
    stats, prior = defaultdict(paired_bounds), Counter()
    counts, remaining, classes = Counter(), Counter(), Counter()
    request_rows = []
    for path in paths:
        if not check_first:
            need(sha_file(path) == ledger[f'{path.parent.name}/commit.json'], 'Block manifest SHA changed')
        block = read_json(path)
        for i in range(block['start'], block['end']):
            if check_first and n == check_first:
                break
            base = f'requests/{i:04d}'
            for name in ('diagnostic.json','timeline.json.gz'):
                rel = f'{base}/{name}'
                need(sha_file(path.parent/rel) == block['files'][rel], 'Sealed request file changed')
            summary = read_json(path.parent/base/'diagnostic.json')
            with gzip.open(path.parent/base/'timeline.json.gz','rt') as fd:
                payload = json.load(fd)
            need(i==n and i==summary['index'] and payload['request_id']==summary['request_id']==cohort[i]['id']
                 and summary['category']==cohort[i]['category'], 'Cohort identity mismatch')
            vals, backlog, cnt, rem = analyze(payload, summary['analysis'])
            n += 1
            classes[summary['category']] += 1
            counts.update(cnt); remaining.update(rem); prior.update(backlog)
            for k, (a, b) in vals.items():
                stats[k][0].extend(a); stats[k][1].extend(b)
            request_rows.append(dict(index=i, request_id=summary['request_id'], category=summary['category'],
                                     **cnt, **rem))
    if check_first:
        need(n == check_first, 'Insufficient sealed requests for offline check')
        print(json.dumps(dict(checked=n, all=counts['all'], second_absent=sum(remaining.values()))))
        return
    official = read_json(root/'report/summary.json')['counts']
    need(n==len(cohort)==80 and len(classes)==8 and set(classes.values())=={10} and counts['all']==official['targets']
         and counts['at_least_two_missing']==official['two_observed_missing'], 'Final cohort or reference totals differ')
    budget(2<<20)
    out = root/'report'
    margins = {k: quantiles(v) for k,v in stats.items()}
    backlog = []
    for depth, subset, metric in sorted({k[:3] for k in prior}):
        yes, no, uncertain = [prior[depth, subset, metric, x] for x in ('yes', 'no', 'uncertain')]
        total = yes + no + uncertain
        need(total == counts['on_time' if subset=='on_time' else 'all']-int(subset=='all')*counts['unknown_deadline'],
             'Unaccounted-for prediction times')
        backlog.append(dict(depth=depth, forecasts=subset, metric=metric, yes=yes, no=no, uncertain=uncertain,
                            n=total, lower_fraction=yes/total, upper_fraction=(yes+uncertain)/total))
    result = dict(requests=n, categories=classes, counts=counts, first_finish_without_second=remaining,
                  signed_margins=margins, prior_demand_at_id=backlog,
                  source_sha256=sha_file(__file__), original_result_sha256=sha_file(root/'complete.json'))
    output_csv(out/'signed_margins.csv',[dict(boundary=k, **v) for k,v in margins.items()])
    output_csv(out/'prior_demand_at_prediction.csv',backlog)
    output_csv(out/'second_absent_by_request.csv',request_rows)
    atomic_json(out/'windows.json',result)
    text = '''# 预取窗口与前层按需搬运

时间单位为毫秒，正余量表示该动作早于目标 Gate 入口截止。`gate_minus_id_ready` 的起点为分数排序完成、预测 ID 交给调度器的 CPU 时刻。`native_id_delivery_minus_prediction` 的终点为原生 Top-6 已可用于按需调度，通常晚于 Gate 截止。第一缺失专家按原策略的预测分数顺序和当时的驻留检查确定。GPU 开始和结束的余量保留时钟校准上下界，CPU 提交分别记录调用和返回。

剩余时间的分母限于预测按时、已检查至少两个缺失专家且第二笔没有实际提交的事件。第一笔结束后至截止的纯墙钟余量，与本请求实测单专家复制的 GPU P50 对比。足长的墙钟区间仍可能被其他搬运占用，实际连续空档由主报告另行计算。

前层按需占用用 ID 交付当时的真实物理复制判断，分同一 Token 已经过的所有层和紧邻前层两种范围。`running` 指复制在执行；`queued_before_start` 指已经提交但尚待 GPU 开始；`outstanding` 包括这两种情况。三者存在交集。`uncertain` 单列时钟边界不确定的观察，不把它们当作空闲。占比按 Token×层事件计算，描述同时发生的状态，不能直接计为模型额外等待。
'''
    text += '\n| 物理搬运或调度时点 | 至截止的余量 P50 区间（ms） | 可测事件 |\n|---|---:|---:|\n'
    for key, label in [('gate_minus_id_ready', '预测 ID 可供调度'),
                       ('gate_minus_first_submit_entry', '第一缺失专家开始提交'),
                       ('gate_minus_first_submit_return', '第一缺失专家提交返回'),
                       ('gate_minus_first_gpu_start', '第一缺失专家 GPU 复制开始'),
                       ('gate_minus_first_gpu_finish', '第一缺失专家 GPU 复制结束')]:
        v = margins.get(key)
        if v:
            text += f'| {label} | [{v["p50_lo_ms"]:.3f}, {v["p50_hi_ms"]:.3f}] | {v["n"]:,} |\n'
    text += '\n| 第二笔没有发起时的第一笔结果 | 事件数 |\n|---|---:|\n'
    for key, label in [('first_not_issued','第一笔也未发起'),
                       ('first_finished_at_or_after_cutoff','第一笔在截止时或之后才完成'),
                       ('first_finished_before_but_less_than_median','第一笔提前完成，余量不足一笔典型复制'),
                       ('at_least_one_median_copy_wall_time','首笔完成后纯墙钟余量足够一笔典型复制'),
                       ('boundary_uncertain','跨越截止或复制时长比较边界'),
                       ('clock_or_reference_unknown','缺时钟校准或单专家复制参照')]:
        text += f'| {label} | {remaining[key]:,} |\n'
    outrow = next((v for v in backlog if (v['depth'],v['forecasts'],v['metric']) ==
                                          ('all_prior_layers','all','outstanding')), None)
    wait = margins.get('first_gpu_start_minus_submit_return')
    if wait:
        text += (f'\n逐笔配对测得，第一笔从 CPU 提交返回到 GPU 标记开始的 P50 为 '
                 f'[{wait["p50_lo_ms"]:.3f}, {wait["p50_hi_ms"]:.3f}] ms。若 GPU 在调用返回前已经开始，'
                 '该值允许为负。复制本身的时长另见 signed_margins.csv。\n')
        lo_wait, hi_wait = counts['queue_wait_lo_ns'], counts['queue_wait_hi_ns']
        if lo_wait:
            low_overlap = counts['prior_overlap_lo_ns']/hi_wait
            high_overlap = min(1, counts['prior_overlap_hi_ns']/lo_wait)
            text += (f'\n以每笔提交返回至 GPU 真正开始的正等待为分母，'
                     f'其中与同一 Token 前层按需 H2D 实际执行区间重叠的比例为 '
                     f'[{low_overlap:.2%}, {high_overlap:.2%}]。这是按各笔等待时间加权的直接重叠，'
                     '不能累加为缩短整条请求的时间。\n')
    if outrow:
        text += (f'\n在 {outrow["n"]:,} 个可读到预测时点的事件中，{outrow["yes"]:,} 次确认同一 Token 的前层仍有'
                 f'未完成的按需复制，{outrow["no"]:,} 次确认没有，{outrow["uncertain"]:,} 次不可判定。'
                 f'确认比例为 {outrow["lower_fraction"]:.2%}。\n')
    (out/'windows.md').write_text(text, encoding='utf8')
    print(json.dumps(dict(checked=n, all=counts['all'], remaining=remaining),ensure_ascii=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', default=ROOT, type=Path)
    cli.add_argument('--check-first', type=int, default=0, help='Validate N sealed requests read-only')
    args=cli.parse_args()
    run(args.root, args.check_first)
