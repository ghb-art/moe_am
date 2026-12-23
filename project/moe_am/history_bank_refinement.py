"""Refine WildChat history capacities, then verify one locked choice on 1,600 prompts."""
from __future__ import annotations

import argparse
import csv
import fcntl
import itertools
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from . import history_bank_capacity as old
from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .history_bank_review import completed_weight_report
from .paper_wildchat_supervisor import budget as space_check

ROOT = old.ROOT.with_name('deepseek_history_bank_refinement_v1')
EXECUTION = old.EXECUTION.with_name(ROOT.name)
WEIGHTS = old.ROOT.with_name('deepseek_wildchat1600_weight_five_v1')
BASE = (1000, 64)
INCUMBENT = (400, 128)
EXAMPLES = ((512, 64), (256, 128))
REQUIRED = {BASE, INCUMBENT, *EXAMPLES}
LIMITS = {'recall_at_6': 0.0025, 'exact_match': 0.0080}
NEW_GRID = tuple(itertools.product(range(256, 513, 32), (48, 56, 64, 80, 96, 128)))
ANCHORS = (set(itertools.product((200, 300, 400, 500, 600), (32, 64, 128)))
           | set(itertools.product((50, 80, 100), (64, 128))) | {BASE})
# Show both examples first in live progress.
PAIRS = tuple(dict.fromkeys((*EXAMPLES, *sorted(ANCHORS), *NEW_GRID)))
STAGES = ('development', '17', '23', 'full1600', 'report')
CONTRACTS = ('test_history_bank_refinement', 'test_bank_refinement_dev', 'test_bank_refinement_full')
PACKAGE = Path(__file__).resolve().parent


def budget(extra=0):
    return space_check(extra, root=ROOT, execution=EXECUTION)


def frozen(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Frozen record changed: {path}')
    else:
        atomic_json(path, value)


def plan():
    # Bind screening data only. Native request outcomes are opened by the final worker.
    paths = (Path(__file__), *(PACKAGE / f'bank_refinement_{part}.py'
                               for part in ('dev', 'full', 'report')),
             PACKAGE / 'history_bank_capacity.py', PACKAGE / 'history_bank_capacity_report.py',
             PACKAGE / 'wildchat_weight_completion.py',
             *(PACKAGE.parent / 'tests' / (name+'.py') for name in CONTRACTS), old.previous.SELECTION,
             old.ROOT/'config.json', old.ROOT/'complete.json')
    return dict(pairs=[list(p) for p in PAIRS], examples=list(map(list, EXAMPLES)),
                baseline=list(BASE), incumbent=list(INCUMBENT), fraction_loss_limits=LIMITS,
                selection='smallest_numeric_payload_meeting_both_point_limits_in_both_orders',
                tie_break=['worst_order_recall_loss','worst_order_exact_loss','mean_token_ms','coarse','fine'],
                sources={str(p):sha_file(p) for p in paths}, retrieval_weights=[0.5,0.5],
                update='LRU; write each completed eligible token', main='physical 2-26, noninitial decode',
                orders=[17,23], development_requests=80, validation_requests=200, final_requests=1600)


def metrics(path):
    with path.open() as src:
        return {(int(r['coarse']), int(r['fine'])): r for r in csv.DictReader(src)}


def losses(baseline, row):
    if (row['events'], row['requests']) != (baseline['events'], baseline['requests']):
        raise ValueError('A capacity has a different event or request denominator')
    return {k:float(baseline[k])-float(row[k]) for k in LIMITS}


def within(loss):
    return all(loss[k] <= ceiling + 1e-12 for k, ceiling in LIMITS.items())


def old_upper_bound(dev):
    # This previously measured feasible arm can prune by bytes without estimating accuracy.
    for scope in ('17', '23'):
        folder = old.ROOT/scope
        receipt = read_json(folder/'complete.json')
        if sha_file(folder/'quality.csv') != receipt['outputs']['quality.csv']:
            raise ValueError('Archived validation summary changed')
        with (folder/'quality.csv').open() as handle:
            selected = {r['arm']:r for r in csv.DictReader(handle) if
                        (r['phase'],r['category'],r['panel']) == ('main','all','layers2_26')}
        if not within(losses(selected[old.Arm(*BASE).name],selected[old.Arm(*INCUMBENT).name])):
            return int(dev[BASE]['numeric_payload_bytes'])
    return int(dev[INCUMBENT]['numeric_payload_bytes'])


def phase_pairs(root, stage):
    if stage=='development':
        return list(PAIRS)
    dev = metrics(root/'development/arms.csv')
    if set(dev) != set(PAIRS):
        raise ValueError('Development grid incomplete')
    if stage=='17':
        ceiling = old_upper_bound(dev)
        return [p for p in PAIRS if p in REQUIRED or int(dev[p]['numeric_payload_bytes']) <= ceiling]
    first = metrics(root/'17/arms.csv')
    if set(first) != set(phase_pairs(root, '17')):
        raise ValueError('First validation order incomplete')
    return [p for p, row in first.items() if p in REQUIRED or within(losses(first[BASE],row))]


def choose(dev, first, second):
    """Sizes are measured payload bytes. Equal scores at the ceiling pass."""
    both = set(first) & set(second)
    rows = []
    for p in sorted(both):
        delta = [losses(table[BASE],table[p]) for table in (first,second)]
        sizes = {int(table[p]['numeric_payload_bytes']) for table in (dev,first,second)}
        if len(sizes)!=1:
            raise ValueError(f'Inconsistent preallocated bytes for {p}')
        if all(within(d) for d in delta):
            rank = (sizes.pop(), *(max(d[k] for d in delta) for k in LIMITS),
                    float(dev[p]['mean_token_ms']), *p)
            rows.append((rank,p))
    if not rows or BASE not in both:
        raise ValueError('Missing paired reference')
    return min(rows)[1]


def screen(root):
    from .history_bank_capacity_report import table as csv_table
    d, a, b = (metrics(root/stage/'arms.csv') for stage in ('development','17','23'))
    if set(a)!=set(phase_pairs(root,'17')) or set(b)!=set(phase_pairs(root,'23')):
        raise ValueError('Validation is incomplete')
    winner = choose(d,a,b)
    choice = dict(coarse=winner[0],fine=winner[1],policy='lru',stride=1,weight=[0.5,0.5],
                  rule=read_json(root/'config.json')['selection'],limits=LIMITS,
                  config_sha256=sha_file(root/'config.json'),
                  arms_sha256={s:sha_file(root/s/'arms.csv') for s in ('development','17','23')})
    records = []
    for p in sorted(d, key=lambda p:(int(d[p]['numeric_payload_bytes']),p)):
        item = dict(coarse=p[0],fine=p[1],numeric_payload_bytes=d[p]['numeric_payload_bytes'],
                    dev_recall=d[p]['recall_at_6'],dev_exact=d[p]['exact_match'],dev_token_ms=d[p]['mean_token_ms'])
        for name, data in (('17',a),('23',b)):
            diff = losses(data[BASE], data[p]) if p in data else {}
            for k in LIMITS:
                item[f'loss_pp_{k}_{name}'] = 100*diff[k] if k in diff else ''
        if p not in a:
            state='larger_than_known_feasible_capacity'
        elif p not in b:
            state='outside_order17_accuracy_budget'
        else:
            state='eligible' if all(within(losses(t[BASE],t[p])) for t in (a,b)) else 'outside_accuracy_budget'
        records.append(dict(**item, decision=state, selected=p==winner))
    csv_table(root/'screening.csv',records)
    rows=['# 粗细库容量细测','',
          '主指标为第 2–26 层非首步。两种顺序使用同一批 200 道题。表中损失为基准减候选，单位为百分点。',
          '', '| 粗＋细 | 数值载荷 MB | CPU 回放 ms/Token | Recall 损失 17／23 | 完整命中损失 17／23 |',
          '|---|---:|---:|---:|---:|']
    for p in dict.fromkeys((BASE,*EXAMPLES,INCUMBENT,winner)):
        gap = [losses(t[BASE],t[p]) for t in (a,b)]
        cells = ['／'.join(f'{100*v[k]:+.4f}' for v in gap) for k in LIMITS]
        rows.append(f"| {p[0]}＋{p[1]} | {int(d[p]['numeric_payload_bytes'])/1e6:.2f} | "
                    f"{float(d[p]['mean_token_ms']):.3f} | {cells[0]} | {cells[1]} |")
    rows+=['',f'在预先登记的 {len(d)} 档中，锁定 {winner[0]}＋{winner[1]}。'
           '两种顺序的点估计均满足 Recall 损失至多 0.25 个百分点、完整命中率损失至多 0.80 个百分点。'
           '只跳过了数值载荷大于已知合格方案，或已在顺序 17 超出预算的候选。两个指定示例均测双序。',
           '', '[全部候选与排除依据](screening.csv) · [开发集](development/arms.csv) · '
           '[顺序 17](17/arms.csv) · [顺序 23](23/arms.csv)','']
    (root/'screening.md').write_text('\n'.join(rows),encoding='utf8')
    frozen(root/'choice.json',choice)


def worker(stage, lease):
    import torch
    from . import bank_refinement_dev as dev
    if not lease or read_json(ROOT/'config.json')!=plan():
        raise ValueError('Missing worker lease or changed research configuration')
    check_lease(lease)
    next_check = 0.
    def guard():
        nonlocal next_check
        instant=time.monotonic()
        if instant>=next_check:
            check_lease(lease)
            next_check=instant+.25
    if stage=='full1600':
        from .bank_refinement_full import run_worker
        run_worker(ROOT,EXECUTION,read_json(ROOT/'choice.json'),lease=lease)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_initialized():
            raise ValueError('CPU-only phase requires no CUDA context')
        torch.set_num_threads(1)
        if stage=='contracts':
            sys.path.insert(0,str(PACKAGE.parent/'tests'))
            suite=unittest.defaultTestLoader.loadTestsFromNames(CONTRACTS)
            result=unittest.TextTestRunner(verbosity=2).run(suite)
            if not result.wasSuccessful() or result.skipped:
                raise RuntimeError('Capacity and checkpoint tests must pass in the fixed image')
            atomic_json(ROOT/'contracts.json',dict(tests=result.testsRun,skipped=0,
                        torch=torch.__version__,config_sha256=sha_file(ROOT/'config.json')))
        elif stage=='development':
            dev.run_development(ROOT,EXECUTION,phase_pairs(ROOT,stage),guard=guard,budget=budget)
        elif stage in ('17','23'):
            dev.run_validation(ROOT,EXECUTION,phase_pairs(ROOT,stage),stage,guard=guard,budget=budget)
            if stage=='23':
                screen(ROOT)
        else:
            from .bank_refinement_report import run_report
            run_report(ROOT,EXECUTION,read_json(ROOT/'choice.json'))
    guard()


def artifact(stage):
    if stage=='contracts':
        return ROOT/'contracts.json'
    if stage=='23':
        return ROOT/'choice.json'
    if stage=='full1600':
        return ROOT/stage/'worker_complete.json'
    if stage=='report':
        return ROOT/'full1600/report.json'
    return ROOT/stage/'complete.json'


def owned_attempt(stage):
    from coarse1000_sampled_v1 import runtime
    from . import gamma_async_guard
    from .prefetch_exit import installed as observe_exit
    from .speculating_experts import usable
    gpu=stage=='full1600'
    label=f'bank-refine-{stage}'
    base=EXECUTION/'guard/attempts'
    owner=ROOT/f'{stage}_owner.json'
    proof=artifact(stage)
    if owner.exists():
        record=read_json(owner)
        if record['sha256']!=sha_file(proof) or not usable(Path(record['attempt']),gpu):
            raise ValueError(f'Prior {stage} owner or artifact differs')
        return
    def command(lease):
        args=['env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1']
        if not gpu:
            args.append('CUDA_VISIBLE_DEVICES=')
        return args+['python3','-B','-m','moe_am.history_bank_refinement','worker',
                     '--stage',stage,'--lease',lease]

    while True:
        attempts=set(base.glob(label+'_*'))
        if proof.exists():
            # A crash between normal container exit and publishing the owner leaves its exact terminal receipt.
            if attempts:
                last=sorted(attempts)[-1]
                if (last/'complete.json').is_file() and read_json(last/'complete.json')['passed'] and usable(last,gpu):
                    atomic_json(owner,dict(attempt=str(last),sha256=sha_file(proof)))
                    return
            if gpu:
                raise RuntimeError('GPU data sealed; verify the previous terminal and release before recovery')
        try:
            if gpu:
                lease_state=EXECUTION/'guard/latest_lease.json'
                with observe_exit(gamma_async_guard,EXECUTION/'gpu_exit_observations.json',
                                  lambda: check_lease(lease_state) or True):
                    attempt=runtime.run_gpu(command,label=label)
            else:
                attempt=runtime.run_cpu(command,label=label)
        except BusinessBusy:
            new=set(base.glob(label+'_*'))-attempts
            if len(new)!=1:
                raise
            attempt=new.pop()
            terminal=read_json(attempt/'terminal.json')
            release=read_json(attempt/'release.json')
            if not (release['released'] and terminal['Pid']==0 and not terminal['Running']
                    and not terminal['OOMKilled'] and (not gpu or release['gpu_release']['verified'])
                    and read_json(attempt/'complete.json')['business_revoked']):
                raise
            atomic_json(ROOT/'status.json',dict(phase=stage,waiting_for_platform=True,updated=now()))
            continue
        atomic_json(owner,dict(attempt=str(attempt),sha256=sha_file(proof)))
        return


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            budget(32<<20)
            frozen(ROOT/'config.json',plan())
            if (ROOT/'complete.json').exists():
                return
            with patch.object(runtime,'ROOT',ROOT),patch.object(runtime,'EXECUTION',EXECUTION),patch.object(runtime,'budget',budget):
                atomic_json(ROOT/'status.json',dict(phase='contracts',updated=now()))
                owned_attempt('contracts')
                # Measured CPU timing must not contend with the preceding experiment.
                atomic_json(ROOT/'status.json',dict(phase='queued',after=str(WEIGHTS),updated=now()))
                while completed_weight_report(WEIGHTS) is None:
                    time.sleep(30)
                for stage in STAGES:
                    atomic_json(ROOT/'status.json',dict(phase=stage,updated=now()))
                    owned_attempt(stage)
            atomic_json(ROOT/'complete.json',dict(choice_sha256=sha_file(ROOT/'choice.json'),
                                                  summary_sha256=sha_file(ROOT/'summary.md'),
                                                  report_sha256=sha_file(artifact('report'))))
            atomic_json(ROOT/'status.json',dict(phase='complete',updated=now()))
        except Exception as exc:
            atomic_json(ROOT/'status.json',dict(phase='interrupted',error=repr(exc),updated=now()))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('run','worker','status'))
    parser.add_argument('--stage',choices=('contracts', *STAGES))
    parser.add_argument('--lease')
    args=parser.parse_args()
    if args.mode=='run':
        run()
    elif args.mode=='worker':
        if args.stage is None:
            parser.error('worker needs --stage')
        worker(args.stage,args.lease)
    else:
        for p in (ROOT/'status.json', *(EXECUTION/f'{s}_progress.json' for s in STAGES[:3]),
                  ROOT/'choice.json',ROOT/'full1600/progress.json'):
            if p.exists():
                print(p.name,read_json(p))


if __name__=='__main__':
    main()
