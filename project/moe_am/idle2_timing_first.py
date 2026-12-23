"""Publish the sealed timing phase independently of the readiness pass."""
import json
from pathlib import Path
from statistics import fmean

from . import idle2_priority_report as report
from .common import atomic_json, now, read_json, sha_file
from .idle_twoahead import ROOT, budget


def main():
    budget(1 << 20)
    cfg = read_json(ROOT / 'config.json')
    reference, workers = report.history(cfg)
    inputs = Path(cfg['input_path'])
    report.require(sha_file(inputs) == cfg['input_sha256'], 'Changed inputs')
    records = [json.loads(line) for line in inputs.read_text().splitlines() if line]
    order = [(row['id'], row['category']) for row in records]

    seals, signatures, groups = {}, {}, {}
    summary, requests, streams = [], [], []
    for arm in ('A', 'B', 'D'):
        per_request = {rid: [] for rid, _ in order}
        walls = []
        origin = 'current' if arm == 'D' else 'historical'
        for repeat in range(3):
            if arm == 'D':
                folder, receipt, rows = report.cell(ROOT, cfg, 'timing', arm, repeat)
                owner = read_json(ROOT / f'owners/idle2_timing_d_r{repeat}.json')
                attempt = Path(owner['attempt'])
                report.require(owner['sha256'] == sha_file(folder / 'complete.json') and
                               sha_file(attempt / 'terminal.json') == owner['terminal_sha256'] and
                               sha_file(attempt / 'release.json') == owner['release_sha256'],
                               'Timing owner or postflight changed')
            else:
                folder, receipt, rows = report.historical_cell(reference, cfg, workers, 'timing', arm, repeat)
            report.require([(r['id'], r['category']) for r in rows] == order, 'Changed request order')
            report.verify_signature(rows, 'timing', arm, signatures)
            seals[str(folder / 'complete.json')] = sha_file(folder / 'complete.json')
            wall = receipt['wall']['continuous_ms']
            walls.append(wall)
            streams.append(dict(arm=arm, origin=origin, round=repeat+1, requests=len(rows),
                                tokens=sum(int(r['decode_steps']) for r in rows), continuous_ms=wall))
            for row in rows:
                obs = report.observations(row)
                report.require(int(row['inflight_max']) <= 1 and row['decode_wait_ms'] == '',
                               'Unexpected transfer credit or timing diagnostics')
                if arm == 'D':
                    dispositions = json.loads(row['twoahead_scheduler_counts'])
                    report.require(obs['twoahead_attempts'] == dispositions['offered'] == 25*int(row['decode_steps'])
                                   and dispositions['offered'] == sum(v for k,v in dispositions.items() if k != 'offered')
                                   and obs['twoahead_started'] == dispositions['started'] <= obs['decode_prefetch_copies'],
                                   'Unreconciled extra transfers')
                else:
                    obs['twoahead_started'] = 0
                per_request[row['id']].append(obs)
        averages = {rid: {k: report.mean_known([r[k] for r in rounds]) for k in report.TIMING}
                    for rid, rounds in per_request.items()}
        groups[arm] = averages
        requests.extend(dict(arm=arm, origin=origin, id=rid, category=cat, **averages[rid]) for rid,cat in order)
        mean = {k: report.mean_known([report.mean_known([averages[rid][k] for rid,c in order if c == cat])
                                      for cat in report.CATEGORIES]) for k in report.TIMING}
        summary.append(dict(arm=arm, origin=origin, **mean, continuous_ms=fmean(walls)))

    out = ROOT / 'timing_first'
    out.mkdir(exist_ok=True)
    pairs = report.paired(groups, signatures['native'])
    files = {'system.csv': summary, 'by_request.csv': requests, 'paired.csv': pairs, 'streams.csv': streams}
    for filename, data in files.items():
        report.write_csv(out / filename, data)
    lines = ['# WildChat 80 题正式计时', '',
             'D 为本轮同一历史行额外提前两层、最多搬一个缺失专家的预取。A、B 分别为历史按需 LRU 和提前一层 Top-6 预取。三组使用相同的 80 条输入、顺序及缓存布局。每题先平均三轮，然后在八类内按题等权，最后八类等权。已逐题核对原生路由、生成 Token 及停止原因，B 与 D 的普通一层预测摘要一致。', '',
             '| 方法 | 完整请求 ms | decode ms/Token | 按需复制/题 | 预取复制/题 | 其中额外复制/题 | 总复制/题 | 连续 80 题 s |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['arm']} {report.ARMS[row['arm']]} | {row['request_ms']:.2f} | "
                     f"{row['decode_ms_per_token']:.3f} | {row['decode_demand_copies']:.2f} | "
                     f"{row['decode_prefetch_copies']:.2f} | {row['twoahead_started']:.2f} | "
                     f"{row['decode_total_copies']:.2f} | {row['continuous_ms']/1000:.2f} |")
    for base in ('A', 'B'):
        diff = {p['metric']: p for p in pairs if p['historical_reference'] == base}
        req, dec = diff['request_ms'], diff['decode_ms_per_token']
        lines.extend(['', f"D 减历史 {base}，完整请求 {req['difference']:+.2f} ms"
                      f"（95% 配对区间 {req['lo95']:+.2f} 至 {req['hi95']:+.2f}），"
                      f"decode {dec['difference']:+.3f} ms/Token"
                      f"（{dec['lo95']:+.3f} 至 {dec['hi95']:+.3f}）。"])
    lines.extend(['', '同类内按完整请求配对重采样 2,000 次，seed 17。三轮包含 80 条不同题。历史与本轮的测量时段不同，区间反映这些题目的配对波动。需求时点是否已就绪需另跑诊断。', '',
                  '复现命令为 `python3 -B -m moe_am.idle2_timing_first`。'])
    (out/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    atomic_json(out/'complete.json', dict(passed=True, scope='timing_only', created=now(), historical=['A','B'],
                                          measured=['D'], source_sha256=sha_file(__file__), receipts=seals,
                                          config_sha256=sha_file(ROOT/'config.json'), inputs_sha256=cfg['input_sha256'],
                                          outputs={k:sha_file(out/k) for k in (*files,'summary.md')}))


if __name__ == '__main__':
    main()
