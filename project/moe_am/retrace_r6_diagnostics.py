"""Read accepted rank-six WildChat runs. Writes a new snapshot, never changes the run."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


LAYERS = list(range(1, 27))
FIELDS = 'predicted ingested valid hits passed rejected no_sample short started invalid undecided no_sample_valid'.split()
COPIES = ['decode_demand_copies', 'decode_prefetch_copies', 'wrong_copies', 'rejected_other_ranks']
PAIRED = ['id', 'source_input_sha256', 'model_input_sha256', 'native_sha256', 'prompt_routes_sha256',
          'generated_ids', 'stop_reason', 'decode_steps']


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(file, expected=None):
    raw = file.read_bytes()
    check(expected is None or sha256(raw).hexdigest() == expected, f'Checksum mismatch at {file}')
    return json.loads(raw)


def schedule(root):
    s = read(root / 'schedule.json')
    log = read(root / 'runs.json')
    runs = log['runs']
    plan = [(p,h) for p in ('r1', 'r2', 'probe') for h in s['rounds'][p]]
    check(s['rounds'] == log['rounds'] and set(plan) == {(p,h) for h in range(1,11)
          for p in ('r1','r2','probe')} and len(plan) == log['planned'] == 30
          and s['rounds']['r1'] == s['rounds']['r2'][::-1]
          and [ (m['phase'],m['h']) for m in runs ] == plan[:len(runs)]
          and len(runs) == log['completed'] == len({m['attempt'] for m in runs})
          and log['complete'] == (len(runs) == 30), 'Inconsistent run ledger')
    priors = read(root / 'prior.json', s['prior_sha256'])['ranks']
    check([x['rank'] for x in priors] == list(range(1,7))
          and all(0 <= x['H'] <= x['N'] and x['N'] and x['H']/x['N'] == x['p0'] for x in priors),
          'Calibration counts do not reproduce rank priors')
    a = s['admission']
    check(a['rank6_score'] == dict(enabled=True, priors=[x['p0'] for x in priors], layer_strength=32,
          expert_strength=16, history_steps=3, threshold_ns=200000, copy_ns=700000)
          and a['q7_admission_ranks'] == [6] and a['q7_ranks'] == list(range(1,7))
          and a['rank6_layers'] == LAYERS and a['rank6_fallback_top5'] == []
          and a['timing_nodes'] == 5 and a['q7_gate_cutoff'] == 'real Gate entry'
          and s['rank6_columns'] == FIELDS and len(s['ids']) == len(set(s['ids'])) == 160,
          'Incorrect Q7-C scope, timing, priors or sample')
    return s, runs


def receipts(root, s, m):
    phase, h, attempt = m['phase'], m['h'], m['attempt']
    folder = root / phase / f'h{h}'
    cfg = read(folder / 'config.json')
    proof = read(folder / 'measurement.json', m['proof'])
    binding = digest(cfg)
    groups = [dict(source=i-1, targets=list(range(i, min(27,i+h)))) for i in range(1,27,h)]
    expected = dict(**s['admission'], width=h, width_phase=phase, width_binding=digest(s),
        groups=groups, caps=[6]*26, top_k=6, requests=160, request_ids=s['ids'],
        input_sha256=s['input_sha256'], timing_probes=phase=='probe', expert_slots=428,
        prefill_arm='B', coarse_records=384, fine_records=64, gpu_sample_bytes=13_000_000_000)
    for key, value in expected.items():
        check(cfg[key] == value, f'{phase}/h{h} configuration mismatch at {key}')
    check(proof['passed'] and proof['binding'] == binding and proof['requests'] == m['requests'] == 160
          and proof['segments'] == [attempt] and Path(proof['attempt']).name == attempt
          and attempt not in ('', '.', '..') and m['gpu_released']
          and not any(m['reset']['cleared'].values()), f'{folder}: invalid receipt or reset')
    steps = 0
    for i, rid in enumerate(s['ids']):
        name = f'attempts/{attempt}/requests/{i:04d}.json'
        r = read(folder / name, proof['files'][name])
        n = r['decode_steps']
        check((r['index'],r['id'],r['attempt'],r['binding'],r['learned_requests']) ==
              (i,rid,attempt,binding,i+1) and 0 <= n <= 64 and r['anchor_queries'] == n*len(groups)
              and len(r['rank6_by_layer']) == 26 and r['forecast_events'] == n*26,
              f'{folder}/{name}: order, binding or forecast mismatch')
        steps += n
        yield r
    check(steps == m['decode_steps'], f'{folder}: inconsistent total decode steps')


def rank6(values, n, label):
    v = dict(zip(FIELDS, values, strict=True))
    valid, start, error = v['valid'], v['started'], v['invalid']
    check(all(type(x) is int and x >= 0 for x in values)
          and n >= v['predicted'] >= v['ingested'] >= valid
          and valid == start + v['rejected'] + v['undecided'] and v['passed'] == start
          and v['no_sample'] <= v['no_sample_valid'] <= valid
          and v['no_sample'] <= start and v['short'] <= v['rejected']
          and error <= start and start-error <= v['hits'] <= valid-error,
          f'{label}: inconsistent original sixth-rank counts')
    v['started_hits'] = start - error
    return {'r6_'+k: x for k,x in v.items()}


def totals(r, sixth, probe, label):
    c = {k:r[k] for k in COPIES}
    pf, wrong = c['decode_prefetch_copies'], c['wrong_copies']
    check(all(type(x) is int and x >= 0 for x in c.values()) and not c['rejected_other_ranks']
          and pf + c['decode_demand_copies'] == r['decode_total_copies']
          and sixth['r6_invalid'] <= wrong <= pf-sixth['r6_started_hits'],
          f'{label}: nonzero rank 1–5 rejection or inconsistent copies')
    c.update(r1to5_started=pf-sixth['r6_started'], r1to5_wrong=wrong-sixth['r6_invalid'])
    if probe:
        t = r['probe_totals']
        check(t['unknown_dependencies'] == 0 and t['wrong_prefetch'] == wrong == r['wrong_prefetch_copies']
              and t['useful_prefetch']+wrong == pf and t['demand_copies'] == c['decode_demand_copies']
              and isclose(r['weight_wait_ms'], t['weight_wait_us']/1000),
              f'{label}: diagnostic receipt mismatch')
        c['weight_wait_ms'] = r['weight_wait_ms']
    elif r['decode_steps']:
        c.update(decode_ms=r['decode_ms'], tpot_ms_total=r['tpot_ms']*r['decode_steps'])
    check(all(isfinite(x) and x >= 0 for x in c.values()), f'{label}: invalid time')
    return {**sixth, **c}


class Stats:
    def __init__(self):
        self.counts, self.means = Counter(), Counter()
        self.steps = self.rows = self.decoded = 0

    def add(self, n, values):
        self.rows += 1
        self.counts.update(values)
        if n:
            self.steps += n
            self.decoded += 1
            self.means.update({k:x/n for k,x in values.items()})

    def row(self, phase, h, layer):
        c = self.counts
        result = dict(phase=phase, h=h, runs=self.rows//160, request_runs=self.rows,
                      with_decode=self.decoded, decode_steps=self.steps)
        if layer:
            result.update(layer=layer, position=(layer-1)%h+1)
        result.update(c)
        if self.decoded:
            for field, value in self.means.items():
                name = 'tpot_ms' if field=='tpot_ms_total' else field+'_per_token'
                result[name] = value/self.decoded
        for name,num,den in [('valid_hit','hits','valid'), ('started_hit','started_hits','started'),
                             ('started','started','valid'), ('rejected','rejected','valid'),
                             ('undecided','undecided','valid')]:
            count = c['r6_'+den]
            result['r6_'+name+'_pct'] = c['r6_'+num]*100/count if count else None
        return result


def report(root, output):
    """Validate one snapshot of runs.json, including only fully accepted runs."""
    root, output = Path(root), Path(output)
    s, runs = schedule(root)
    stats = defaultdict(Stats)
    native, forecasts = {}, {}
    for m in runs:
        h, p = m['h'], m['phase']
        for r in receipts(root, s, m):
            i, n = r['index'], r['decode_steps']
            label = f'{p}/h{h}/{i}'
            identity = [r[k] for k in PAIRED]
            check(native.setdefault(i,identity) == identity
                  and forecasts.setdefault((h,i),r['forecast_sha256']) == r['forecast_sha256'],
                  f'{label}: unpaired output, routing or repeated predictions')
            data = [rank6(values,n,f'{label}/L{l}') for l,values in enumerate(r['rank6_by_layer'],1)]
            overall = Counter()
            for v in data:
                overall.update(v)
            full = totals(r, overall, p=='probe', label)
            for phase in (['probe'] if p=='probe' else [p,'formal']):
                stats[phase,h,0].add(n,full)
                for l,v in enumerate(data,1):
                    stats[phase,h,l].add(n,v)
    output.mkdir(parents=True, exist_ok=False)
    for filename, by_layer in [('by_h.csv', False), ('by_layer.csv', True)]:
        rows = [stats[k].row(*k) for k in sorted(stats) if bool(k[2]) == by_layer]
        columns = list(dict.fromkeys(k for row in rows for k in row)) or ['phase','h']
        with (output / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(passed=bool(runs), complete=len(runs)==30, schedule_digest=digest(s),
                   admission=s['admission'], verified_runs=len(runs), checked_request_runs=len(runs)*160,
                   rejected_other_ranks=sum(v.counts['rejected_other_ranks'] for (p,h,l),v in stats.items()
                                            if not l and p!='formal'),
                   runs=[{k:m[k] for k in ('phase','h','attempt','proof')} for m in runs])
    (output / 'audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (output / 'README.md').write_text(
        '# 原始第六名准入诊断\n\n'
        '只汇总 runs.json 已验收的完整轮次。r1 和 r2 分列，formal 汇总该 H 已完成的正式轮。'
        'probe 单列，等权重时间仅从该轮读取。禁止将 formal 与 r1、r2 重复相加。\n\n'
        'by_h.csv 汇总全部 26 层。by_layer.csv 按物理层汇总第六名。'
        '原始回执未分层保存总按需搬运、总误预取和等待时间。'
        '计数列为各轮之和。每 token 列先按题除以实际解码步数，再对有解码步的题和轮次等权平均。'
        '含首个解码步。百分比按合并计数计算。空白表示缺少观测或分母为零。\n\n'
        'r6_valid 表示调度器接收时尚未分槽的第六名。r6_hits 表示其中被真实 Gate 选中的次数。'
        'r6_started 和 r6_passed 均为实际启动的复制，含无时间样本放行。r6_invalid 为启动后未被选中。'
        'r6_valid_hit_pct 和 r6_started_hit_pct 分别基于所有有效候选与实际启动候选。'
        'r6_rejected 为阈值拒绝，r6_undecided 为没有最终准入决定。'
        '这两类与已启动三者之和等于有效数，相应百分比以有效数为分母。\n\n'
        'wrong_copies 覆盖所有排名。rejected_other_ranks 逐题核对前五名的阈值拒绝次数为零，'
        '这些候选仍受驻留、到期和资源限制。汇总回执无法按事件重算每次概率与剩余时间。\n',
        encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = report(args.root, args.output)
    print(f"Verified {result['verified_runs']}/30 runs, {result['checked_request_runs']} request runs")
