"""Cross eight nested coarse-bank capacities with five LRU capacities on frozen WildChat streams."""
from __future__ import annotations

import argparse
import fcntl
import itertools
import math
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from . import history_bank_capacity as capacity
from .history_bank_refinement import BASE, LIMITS, WEIGHTS, frozen, losses, metrics, within
from .paper_wildchat_supervisor import budget as space_check

ROOT = capacity.ROOT.with_name('deepseek_history_bank_grid40_weighted_v2')
EXECUTION = capacity.EXECUTION.with_name(ROOT.name)
COARSE = tuple(range(128, 1025, 128))
FINE = (16, 32, 64, 96, 128)
PAIRS = tuple(itertools.product(COARSE, FINE))
ARMS = (BASE, *PAIRS)
SCOPES = ('development', '17', '23')
STAGES = ('contracts', 'select', 'sources', 'recover', 'export', *SCOPES, 'screen', 'full1600', 'report')
GPU = {'select', 'recover', 'full1600'}
PACKAGE = Path(__file__).resolve().parent
CONTRACTS = ('test_history_bank_grid40', 'test_capacity_grid_reps', 'test_capacity_grid_bank',
             'test_bank_refinement_dev', 'test_bank_refinement_full', 'test_grid40_weight_choice',
             'test_bank_grid_weight_replay', 'test_bank_grid_weight_final')


def budget(extra=0):
    return space_check(extra, root=ROOT, execution=EXECUTION)


def plan():
    from .grid40_weight_choice import rule
    sources = [Path(__file__), *(PACKAGE / (name+'.py') for name in
               ('bank_refinement_dev', 'bank_refinement_full', 'bank_refinement_report',
                'grid40_weight_choice','bank_grid_weight_replay','bank_grid_weight_final',
                'wildchat_weight_completion','wildchat_weight_completion_report','wildchat_weight_1600',
                'capacity_grid_reps', 'capacity_grid_bank', 'history_bank_capacity',
                'history_bank_capacity_report', 'history_bank_refinement')),
               *(PACKAGE.parent/'tests'/(name+'.py') for name in CONTRACTS),
               PACKAGE.parent/'coarse1000_sampled_v1/selector.py',
               PACKAGE.parent/'coarse1000_sampled_v1/sampling.py',
               capacity.previous.SELECTION, capacity.ROOT/'config.json', capacity.ROOT/'complete.json']
    return dict(pairs=[list(pair) for pair in PAIRS], comparison_reference=list(BASE),
                coarse_order='nested selection rank; continue original selection at rank 1000 for 24 more',
                scopes=list(SCOPES), sample_sizes=[80,200,200], same_200_in_both_orders=True,
                all_40_in_every_scope=True, fine_policy='lru', stride=1, retrieval_weights=rule(),
                bank_selection_weights=[.5,.5], weight_source=str(WEIGHTS),
                reference_weight='same locked retrieval weight as every capacity',
                final_cohort_reused_for_weight_selection=True,
                selection='smallest measured numeric payload satisfying both limits in both orders',
                tie_break=['worst_recall_loss','worst_exact_loss','development_mean_token_ms','coarse','fine'],
                fraction_loss_limits=LIMITS, panel='physical 2-26, noninitial decode',
                final_requests=1600, final_arms='one locked winner paired with original 1000+64',
                paired_bootstrap_draws=2000, seed=17,
                sources={str(path):sha_file(path) for path in sources})


def assess(development, first, second):
    tables = (development, first, second)
    if any(set(table) != set(ARMS) for table in tables):
        raise ValueError('Need every one of the 40 capacities and the reference in each stream')
    records = []
    eligible = []
    for coarse, fine in PAIRS:
        p = (coarse, fine)
        sizes = {int(table[p]['numeric_payload_bytes']) for table in tables}
        if len(sizes) != 1 or min(sizes) <= 0:
            raise ValueError(f'Capacity {p} has inconsistent measured sizes')
        size = sizes.pop()
        item = dict(coarse=coarse, fine=fine, numeric_payload_bytes=size,
                    development_ms_per_token=float(development[p]['mean_token_ms']))
        if not math.isfinite(item['development_ms_per_token']) or item['development_ms_per_token'] < 0:
            raise ValueError(f'Missing development timing for {p}')
        shifts = []
        for scope, table in zip(SCOPES, tables):
            shift = losses(table[BASE], table[p])
            for key in LIMITS:
                value = float(table[p][key])
                if not (0 <= value <= 1 and 0 <= float(table[BASE][key]) <= 1):
                    raise ValueError(f'Invalid quality at {scope}, {p}')
                item[f'{key}_{scope}'] = value
                item[f'loss_pp_{key}_{scope}'] = 100*shift[key]
            if scope != 'development':
                shifts.append(shift)
        item['eligible'] = all(within(shift) for shift in shifts)
        if item['eligible']:
            eligible.append((size, *(max(s[k] for s in shifts) for k in LIMITS),
                             item['development_ms_per_token'], p))
        records.append(item)
    winner = min(eligible)[-1] if eligible else None
    for item in records:
        item['selected'] = (item['coarse'], item['fine']) == winner
    return winner, records


def scope_metrics(folder, percent, lock_sha):
    path = folder/'arms.csv'
    outputs = read_json(folder/'complete.json')['outputs']
    plan_path = folder/'plan.json'
    scope_plan = read_json(plan_path)
    if (sha_file(path) != outputs['arms.csv'] or sha_file(plan_path) != outputs['plan.json'] or
            scope_plan.get('attention_percent') != percent or scope_plan.get('weight_choice_sha256') != lock_sha):
        raise ValueError(f'Screening input or retrieval weight changed: {folder.name}')
    rows = metrics(path)
    if any(int(row['attention_percent']) != percent or int(row['moe_percent']) != 100-percent
           for row in rows.values()):
        raise ValueError(f'Some capacity rows used another retrieval weight: {folder.name}')
    return rows


def screen(root, guard):
    import numpy as np
    from . import history_bank_capacity_report as report
    from .grid40_weight_choice import read_weight
    weight = read_weight(root)
    percent = weight['attention_percent']
    lock_sha = sha_file(root/'weight_choice.json')
    by_scope = {scope:scope_metrics(root/scope, percent, lock_sha) for scope in SCOPES}
    winner, records = assess(*(by_scope[s] for s in SCOPES))
    for record in records:
        record.update(attention_percent=percent, moe_percent=100-percent)
    report.table(root/'screening.csv', records)
    intervals = []
    cohorts = capacity.cohorts()
    for scope in ('17','23'):
        table = by_scope[scope]
        groups = report.groups_for(cohorts[scope])
        arrays = {}
        for pair in ARMS:
            guard()
            row = table[pair]
            src = Path(row['counts_path'])
            if sha_file(src) != row['counts_sha256']:
                raise ValueError(f'Counts changed for {scope}, {pair}')
            arm = capacity.Arm(*pair)
            with np.load(src, allow_pickle=False) as f:
                arrays[arm] = f['counts']
            if pair != BASE:
                intervals.extend(dict(order=scope, attention_percent=percent, moe_percent=100-percent, **r) for r in
                                 report.contrast(capacity.Arm(*BASE), arm, arrays, groups, bootstrap=True))
                del arrays[arm]
    report.table(root/'screening_intervals.csv', intervals)
    best = max(records, key=lambda r:(r['recall_at_6_17']+r['recall_at_6_23'],
                                      r['exact_match_17']+r['exact_match_23'], -r['numeric_payload_bytes']))
    choice = dict(coarse=winner[0] if winner else None, fine=winner[1] if winner else None,
                  eligible_count=sum(r['eligible'] for r in records), policy='lru', stride=1,
                  attention_percent=percent, weight=weight['weight'], weight_lock_sha256=lock_sha,
                  highest_mean_recall_pair=[best['coarse'],best['fine']], limits=LIMITS,
                  config_sha256=sha_file(root/'config.json'),
                  arms_sha256={s:sha_file(root/s/'arms.csv') for s in SCOPES},
                  screening_sha256=sha_file(root/'screening.csv'),
                  intervals_sha256=sha_file(root/'screening_intervals.csv'))
    winner_text = f'{winner[0]}＋{winner[1]}' if winner else '无合格组合'
    lines = ['# WildChat 粗库与 LRU 细库容量', '',
             f'五档权重试验选出的检索比例为 **a:m＝{percent}:{100-percent}**。'
             '40 种容量与 1000＋64 参照使用同一比例，固定粗库沿用原代表排名。'
             '选比例和最终复核容量使用了同一批 1600 题，最终结果描述这批题上的配对容量差异。','',
             f'40 种组合中有 {choice["eligible_count"]} 种在两种顺序上同时满足精度预算，'
             f'按数值载荷选出的配置为 **{winner_text}**。'
             f'两种顺序平均 Recall 最高的是 {best["coarse"]}＋{best["fine"]}。', '',
             '表内为同一批 200 题按顺序 17／23 得到的结果。主集排除首 decode，层为 2–26。'
             '精度预算以原 1000＋64 为参照，Recall@6 损失至多 0.25 个百分点，完整命中率损失至多 0.80 个百分点。'
             '耗时来自 80 题开发流中的固定 5 题、每题 3 轮 CPU 回放。','',
             '| 粗＋细 | 数值载荷 MB | Recall@6（17／23）| 完整命中率（17／23）| 开发回放 ms/Token | 合格 |',
             '|---|---:|---:|---:|---:|:---:|']
    eligible_pairs = {(r['coarse'], r['fine']) for r in records if r['eligible']}
    def paired_percent(a, b, metric):
        return '／'.join(f'{float(row[metric]):.3%}' for row in (a,b))

    for pair in ARMS:
        dev, a, b = (by_scope[s][pair] for s in SCOPES)
        ok = '参照' if pair == BASE else ('是' if pair in eligible_pairs else '否')
        lines.append(f'| {pair[0]}＋{pair[1]} | {int(dev["numeric_payload_bytes"])/1e6:.2f} | '
                     f'{paired_percent(a,b,"recall_at_6")} | {paired_percent(a,b,"exact_match")} | '
                     f'{float(dev["mean_token_ms"]):.3f} | {ok} |')
    lines += ['', '两种顺序使用相同请求，不能把它们算成 400 道独立题。验证数据曾用于早期容量研究。'
              '区间是按类别重采样完整请求的配对区间。', '',
              '[全部点估计](screening.csv) · [相对参照的配对区间](screening_intervals.csv)', '']
    rendered = '\n'.join(lines)
    (root/'screening.md').write_text(rendered, encoding='utf8')
    if winner is None:
        (root/'summary.md').write_text(rendered+'\n本轮未锁定候选，未进入 1600 题验证。\n', encoding='utf8')
    frozen(root/'choice.json', choice)


def proof(stage):
    paths = {'contracts':'contracts.json', 'select':'extension/selection.json',
             'sources':'extension/missing.json', 'recover':'extension/native.json', 'export':'extension/bank.json',
             'screen':'choice.json', 'full1600':'full1600/worker_complete.json', 'report':'full1600/report.json'}
    return ROOT/paths.get(stage, f'{stage}/complete.json')


def worker(stage, lease):
    import torch
    from .grid40_weight_choice import read_weight
    if not lease or read_json(ROOT/'config.json') != plan():
        raise ValueError('Missing lease or changed research configuration')
    check_lease(lease)
    weight = read_weight(ROOT)
    last_check = 0.
    def guard():
        nonlocal last_check
        instant = time.monotonic()
        if instant >= last_check:
            check_lease(lease)
            last_check = instant + .25
    if stage not in GPU:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
            raise ValueError('CPU worker requires CUDA hidden')
    torch.set_num_threads(1)
    if stage == 'contracts':
        sys.path.insert(0, str(PACKAGE.parent/'tests'))
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(CONTRACTS))
        if not result.wasSuccessful() or result.skipped:
            raise RuntimeError('One or more fixed-image capacity tests failed or skipped')
        atomic_json(proof(stage), dict(tests=result.testsRun, torch=torch.__version__, config_sha256=sha_file(ROOT/'config.json')))
    elif stage == 'select':
        from .capacity_grid_reps import select
        select(ROOT, lease=lease, guard=guard, budget=budget)
    elif stage in ('sources', 'recover', 'export'):
        from . import capacity_grid_bank as bank
        if stage == 'recover':
            bank.recover_values(ROOT, lease=lease, guard=guard, budget=budget)
        else:
            handler = bank.init_sources if stage == 'sources' else bank.export_bank
            handler(ROOT, guard=guard, budget=budget)
    elif stage in SCOPES:
        from . import bank_grid_weight_replay as replay
        settings = dict(guard=guard, budget=budget, attention_percent=weight['attention_percent'])
        if stage == 'development':
            replay.run_development(ROOT, EXECUTION, ARMS, **settings)
        else:
            replay.run_validation(ROOT, EXECUTION, ARMS, stage, **settings)
    elif stage == 'screen':
        screen(ROOT, guard)
    elif stage == 'full1600':
        from .bank_grid_weight_final import run_worker
        run_worker(ROOT, EXECUTION, read_json(proof('screen')), lease=lease)
    elif stage == 'report':
        from .bank_grid_weight_final import run_report
        run_report(ROOT, EXECUTION, read_json(proof('screen')))
    guard()


def owned_attempt(stage):
    from coarse1000_sampled_v1 import runtime
    from . import gamma_async_guard
    from .prefetch_exit import installed as observe_exit
    from .speculating_experts import usable

    gpu = stage in GPU
    artifact = proof(stage)
    owner = ROOT/f'{stage}_owner.json'
    if owner.exists():
        receipt = read_json(owner)
        if receipt['sha256'] != sha_file(artifact) or not usable(Path(receipt['attempt']), gpu):
            raise ValueError(f'Stage {stage} has a changed result or release record')
        return

    def command(lease):
        args = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
        if not gpu:
            args.append('CUDA_VISIBLE_DEVICES=')
        return args+['python3', '-B', '-m', 'moe_am.history_bank_grid40', 'worker',
                     '--stage', stage, '--lease', lease]

    base = EXECUTION/'guard/attempts'
    label = f'bank-grid40-{stage}'
    while True:
        attempts = set(base.glob(label+'_*'))
        if artifact.is_file() and attempts:
            previous = max(attempts)
            if (previous/'complete.json').is_file() and read_json(previous/'complete.json')['passed'] and usable(previous, gpu):
                atomic_json(owner, dict(attempt=str(previous), sha256=sha_file(artifact)))
                return
            if gpu:
                raise RuntimeError(f'{stage} data saved but GPU release requires verification')
        try:
            if gpu:
                with observe_exit(gamma_async_guard, EXECUTION/f'{stage}_exit.json',
                                  lambda: check_lease(EXECUTION/'guard/latest_lease.json') or True):
                    attempt = runtime.run_gpu(command, label=label)
            else:
                attempt = runtime.run_cpu(command, label=label)
        except BusinessBusy:
            current = set(base.glob(label+'_*')) - attempts
            if len(current) != 1:
                raise
            attempt = current.pop()
            release, terminal = (read_json(attempt/name) for name in ('release.json','terminal.json'))
            if not (release['released'] and terminal['Pid'] == 0 and not terminal['Running']
                    and not terminal['OOMKilled'] and (not gpu or release['gpu_release']['verified'])
                    and read_json(attempt/'complete.json')['business_revoked']):
                raise
            atomic_json(ROOT/'status.json', dict(phase=stage, waiting_for_platform=True, updated=now()))
            continue
        atomic_json(owner, dict(attempt=str(attempt), sha256=sha_file(artifact)))
        return


def run():
    from coarse1000_sampled_v1 import runtime
    from .grid40_weight_choice import lock_weight
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            frozen(ROOT/'config.json', plan())
            if (ROOT/'complete.json').exists():
                return
            atomic_json(ROOT/'status.json', dict(phase='queued', after=str(WEIGHTS), candidates=40,
                                                 waiting_for='sealed_five_weight_report', updated=now()))
            while (weight := lock_weight(ROOT, upstream=WEIGHTS)) is None:
                time.sleep(30)
            budget(32 << 20)
            with patch.object(runtime,'ROOT',ROOT), patch.object(runtime,'EXECUTION',EXECUTION), patch.object(runtime,'budget',budget):
                for stage in STAGES:
                    if stage == 'recover' and read_json(proof('sources'))['missing_requests'] == 0:
                        continue
                    if stage in ('full1600', 'report') and read_json(proof('screen'))['coarse'] is None:
                        continue
                    atomic_json(ROOT/'status.json', dict(phase=stage, candidates=40,
                                attention_percent=weight['attention_percent'], updated=now()))
                    owned_attempt(stage)
            atomic_json(ROOT/'complete.json', dict(choice_sha256=sha_file(proof('screen')),
                        weight_choice_sha256=sha_file(ROOT/'weight_choice.json'),
                        summary_sha256=sha_file(ROOT/'summary.md'), final1600=proof('report').exists(),
                        predecessors={s:sha_file(ROOT/f'{s}_owner.json') for s in STAGES if (ROOT/f'{s}_owner.json').exists()}))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except Exception as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run','worker','status'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.mode == 'run':
        run()
    elif args.mode == 'worker':
        if not args.stage:
            parser.error('worker requires --stage')
        worker(args.stage, args.lease)
    else:
        for path in (ROOT/'status.json', ROOT/'weight_choice.json', *(EXECUTION/f'{s}_progress.json' for s in SCOPES),
                     ROOT/'choice.json', ROOT/'full1600/progress.json'):
            if path.is_file():
                print(path.name, read_json(path))
        if (ROOT/'status.json').exists() and read_json(ROOT/'status.json')['phase'] == 'queued' and (WEIGHTS/'progress.json').exists():
            print('preceding weight study', read_json(WEIGHTS/'progress.json'))


if __name__ == '__main__':
    main()
