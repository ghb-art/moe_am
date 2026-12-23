"""Run the requested three- and four-layer Top-k plans on one guarded model."""

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import shlex
from statistics import fmean

from . import warm_block3 as reference, warm_lookahead as rolling
from .cache_followup_live import require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import atomic_json, digest, now, read_json, sha_file


CODES = ('666', '665', '655', '6666', '6665', '6655', '6555', '6554', '6544')
RUN_ORDER = ('666', '6666', '665', '6665', '655', '6655', '6555', '6554', '6544')
ROOT = reference.ROOT.with_name('deepseek_wildchat_lru24g_block_grid_v2')
EXECUTION = reference.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-wildchat-block-grid-v2'
OUTPUT = ROOT / 'grid'


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **fields))


def budget(extra=0):
    measured = reference.trial.disk_budget(extra, root=ROOT, execution=EXECUTION)
    require(measured['new_bytes'] + extra <= 64 << 20, 'New grid result budget exceeded')
    return measured


def configuration():
    baseline = read_json(reference.ROOT / 'complete.json')
    old_cfg = reference.ROOT / 'config.json'
    cfg = read_json(old_cfg)
    require(cfg == reference.configuration() and baseline['passed']
            and baseline['config_sha256'] == sha_file(old_cfg), 'The sealed 6/5/4 reference changed')
    reference.trial.baseline.checked_outputs(reference.ROOT / 'report', baseline['files'])
    sources = dict(cfg['sources'])
    for name in ('moe_am/warm_block_grid.py', 'moe_am/warm_block_grid_live.py',
                 'moe_am/warm_block_grid_policy.py', 'tests/test_warm_block_grid.py'):
        sources[name] = sha_file(reference.trial.PROJECT / name)
    return dict(cfg, sources=sources, old_block3_complete_sha256=sha_file(reference.ROOT / 'complete.json'),
                plans={code: [int(k) for k in code] for code in CODES}, run_order=list(RUN_ORDER),
                scope='same 80 requests in order; each configuration independently reset after smoke and warmup',
                new_rounds=1, benchmark_jobs=[['timing', 'grid', 0]],
                arms={code: 'block' + str(len(code)) + ' Top-' + '/'.join(code) for code in CODES})


def read_cell(code, cfg):
    from .warm_block_grid_policy import prepare

    path = OUTPUT / code
    receipt = read_json(path / 'complete.json')
    require((receipt['name'], receipt['passed'], receipt['binding'], receipt['order_sha256']) ==
            (code, True, digest(cfg), cfg['order_sha256']), 'Wrong completed plan')
    reference.trial.baseline.checked_outputs(path, receipt['files'])
    rows = rolling._read_csv(path / 'requests.csv')
    policy = prepare(tuple(cfg['plans'][code]))
    require([int(r['index']) for r in rows] == list(range(80)) and
            sum(int(r['decode_steps']) for r in rows) == 5093 and
            all(int(r['history_lookups']) == int(r['decode_steps']) * len(policy.anchors)
                and int(r['inflight_max']) <= 1 for r in rows),
            'Incorrect full-stream or lookup coverage')
    return receipt, rows


def quality(code, rows, cfg):
    from .warm_block_grid_policy import prepare, TARGETS

    policy = prepare(tuple(cfg['plans'][code]))
    results = []
    for h, width in policy.caps.items():
        counts = {key: sum(int(row[f'h{h}_{key}']) for row in rows) for key in
                  ('attempts', 'valid', 'id_before_gate', 'hits', 'copies', 'selected')}
        attempts, hits, copies, selected = (counts[k] for k in ('attempts', 'hits', 'copies', 'selected'))
        require(attempts == sum(policy.horizon(layer) == h for layer in TARGETS) * 5093
                and 0 <= hits <= counts['valid'] * width and 0 <= selected <= copies <= counts['valid'] * width,
                'Invalid forecast or physical copy count')
        results.append(dict(code=code, position=h, cap=width, **counts,
                            recall_top6=hits/(6*attempts), candidate_precision=hits/(width*attempts),
                            copies_per_request=copies/80))
    require(sum(r['copies'] for r in results) == sum(int(r['decode_prefetch_copies']) for r in rows),
            'Forecast-copy totals differ')
    return results


def report(cfg):
    _, baseline = reference._cell('timing', read_json(reference.ROOT / 'config.json'))
    signature = lambda arr: [tuple(row[k] for k in rolling.NATIVE) for row in arr]
    native = signature(baseline)
    baseline_mean = fmean(rolling._metrics(row)['decode_ms_per_token'] for row in baseline)
    signatures, summaries, breakdown, by_request, cycles = {}, [], [], [], []
    for code in CODES:
        receipt, rows = read_cell(code, cfg)
        require(signature(rows) == native, f'{code} changed native request outcomes')
        ranks = [row['prediction_sha256'] for row in rows]
        if len(code) == 3:
            require(ranks == [row['prediction_sha256'] for row in baseline],
                    'Three-layer caps changed the actual predictions relative to 6/5/4')
        require(signatures.setdefault(len(code), ranks) == ranks,
                'Rank caps altered the underlying prediction result')
        stats = quality(code, rows, cfg)
        breakdown.extend(stats)
        metrics = [rolling._metrics(r) for r in rows]
        by_request.extend(dict(code=code, id=row['id'], category=row['category'], **m)
                          for row, m in zip(rows, metrics, strict=True))
        total_pred, hits = (sum(r[key] for r in stats) for key in ('attempts', 'hits'))
        summaries.append(dict(code=code, block_length=len(code), requests=80, real_decode=5093,
                              **{key: fmean(r[key] for r in metrics) for key in metrics[0]},
                              recall_top6=hits/(total_pred*6), history_lookups=int(rows[0]['history_lookups']) /
                              int(rows[0]['decode_steps']), continuous_wall_s=receipt['wall']['continuous_ms']/1000,
                              max_sample_bytes=max(int(r['device_sample_peak']) for r in rows)))
        cycles.extend(dict(code=code, **r) for r in rolling._read_csv(OUTPUT / code / 'cycles.csv'))
    summaries.sort(key=lambda r: r['decode_ms_per_token'])
    fastest = summaries[0]['code']
    grouped = {code: {r['id']: r for r in by_request if r['code'] == code} for code in CODES}
    pairs = []
    for code in CODES:
        for reference_code in ('654', fastest) if code != fastest else ('654',):
            other = ({r['id']: rolling._metrics(r) for r in baseline} if reference_code == '654'
                     else grouped[reference_code])
            for metric in ('decode_ms_per_token', 'request_ms', 'demand_per_request',
                           'prefetch_per_request', 'copies_per_request'):
                ds = [grouped[code][r['id']][metric] - other[r['id']][metric] for r in baseline]
                mean, lo, hi = paired_bootstrap(ds, [r['category'] for r in baseline])
                pairs.append(dict(code=code, reference=reference_code, metric=metric, difference=mean,
                                  lo95=lo, hi95=hi))
    output = ROOT / 'report'
    output.mkdir(exist_ok=True)
    budget(2 << 20)
    for name, rows in (('system.csv', summaries), ('by_horizon.csv', breakdown),
                       ('by_request.csv', by_request), ('paired.csv', pairs), ('by_cycle.csv', cycles)):
        write_csv(output / name, rows)
    lines = ['# 三层／四层预取候选组合实测', '',
             '9 个组合各跑同序 80 道 WildChat，均有 5,093 次真实 decode。'
             '模型驻留复用，组合间独立重置历史和专家缓存，组内暖缓存。'
             '每个组合在正式计时前完成两道 8 步诊断。',
             '24 GB 显存采样预算、895 槽分层 LRU、真实需求优先和最多一笔在途预取。'
             '每 Token 的历史检索次数为三层组 9 次、四层组 7 次。',
             '同组长的完整六专家预测逐题一致。所有生成、停止原因和原生路由逐题一致。'
             '各组合正式计时一轮，按请求等权，历史 6/5/4 用于参照。', '',
             '| 组长 | 候选 | Decode ms/Token | 完整请求秒 | 真实 Top-6 覆盖 | 按需复制/题 | 预取复制/题 | 总复制/题 |',
             '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:
        lines.append(f"| {r['block_length']} | {'/'.join(r['code'])} | {r['decode_ms_per_token']:.3f} | "
                     f"{r['request_ms']/1000:.3f} | {r['recall_top6']:.2%} | {r['demand_per_request']:.1f} | "
                     f"{r['prefetch_per_request']:.1f} | {r['copies_per_request']:.1f} |")
    delta = next(r for r in pairs if r['code'] == fastest and r['reference'] == '654' and
                 r['metric'] == 'decode_ms_per_token')
    lines += ['', f"历史三层 6/5/4 为 {baseline_mean:.3f} ms/Token。"
              f"本轮最快组合 {'/'.join(fastest)}，相差 {delta['difference']:+.3f} ms/Token"
              f"（配对 95% 区间 {delta['lo95']:+.3f} 至 {delta['hi95']:+.3f}）。",
              '请求级区间反映固定题间变化。组合各仅新测一轮，最小点估计仍受跨时段波动影响。',
              '诊断窗口从相邻两层的 attention 结束划分，记录实际复制与该窗口的交集。'
              '诊断只覆盖两题，含模型提交与等待间隙，独立于正式计时。', '',
              '[预测位置](by_horizon.csv) · [两题周期](by_cycle.csv) · [配对区间](paired.csv)', '']
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else
            'moe_am.warm_block_grid' if arg == 'moe_am.idle_twoahead' else arg
            for arg in reference.trial.launch_command()]


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg, path = configuration(), ROOT / 'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen grid experiment changed')
            if (ROOT / 'complete.json').exists():
                return
            budget(16 << 20)
            atomic_json(path, cfg)
            (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n\n'
                'python3 -B -m moe_am.warm_block_grid status\n', encoding='utf8')
            attempt = _derive(reference.trial.baseline.stage_attempt,
                              (("'moe_am.cache_followup_live'", "'moe_am.warm_block_grid_live'"),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('contracts')
            attempt('grid_contracts', ROOT / 'contracts.json',
                    ['python3', '-B', '-m', 'tests.test_warm_block_grid', '--contracts', str(ROOT)])
            publish('timing', progress=str(OUTPUT / 'progress.json'))
            job = dict(stage='timing', arm='grid', policy='lru', round=0, output=str(OUTPUT),
                       binding=digest(cfg), config_sha256=sha_file(path))
            attempt('grid_timing', OUTPUT / 'complete.json', None, gpu=True, job=job)
            publish('report')
            files = report(cfg)
            atomic_json(ROOT / 'complete.json', dict(passed=True, files=files, config_sha256=sha_file(path)))
            publish('complete', report=str(ROOT / 'report' / 'summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    if args.command == 'run':
        run()
    else:
        path = ROOT / 'status.json'
        state = read_json(path) if path.exists() else dict(phase='not_started')
        progress = OUTPUT / 'progress.json'
        if progress.is_file():
            state['grid'] = read_json(progress)
        print(json.dumps(state, ensure_ascii=False, indent=2))
