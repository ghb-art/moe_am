"""Guarded 560-slot logical replay of the already selected trajectory policy.

The prior 256-slot experiment, 288/72/40 split and trained_transition lock
are read-only inputs.  This companion campaign does not select a policy again:
it reports all four strategies descriptively, while its predetermined
comparison is trained_transition versus LRU.  No model, GPU, prefill,
prefetch, live expert transfer, or production latency is measured.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import trajectory_cache_controller as base
from . import trajectory_expert_cache_sim as policy
from . import trajectory_expert_cache_sim_560 as sim

PROJECT = Path('/opt/moe/project')
ROOT = Path('/opt/moe/data/results/deepseek_expert_cache_560_v1')
EX = Path('/opt/moe/data/execution/deepseek_expert_cache_560_v1')
OLD_ROOT = base.ROOT
OLD_EX = base.EX
MODEL = base.MODEL
CAP = 64 << 20
TOTAL_CAP = 36 << 30
DISK_RESERVE = 20 << 30
STAGES = ('explore', 'confirm', 'report')
SELECTED = 'trained_transition'
SOURCES = ('moe_am/trajectory_cache_560_controller.py',
           'moe_am/trajectory_expert_cache_sim_560.py',
           'tests/test_trajectory_cache_560_controller.py',
           'tests/test_trajectory_expert_cache_sim_560.py',
           'moe_am/trajectory_expert_cache_sim.py',
           'moe_am/trajectory_cache_controller.py',
           'moe_am/expert_trace_data.py', 'moe_am/common.py',
           'moe_am/cpu_fast_pipeline.py', 'moe_am/cpu_incremental_cpu_guard.py',
           'moe_am/c4_guarded_docker_v1.py', 'moe_am/gamma_gc_budget_guard_v1.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    return {name: sha_file(PROJECT / name) for name in SOURCES}


def budget(additional=0):
    from .gamma_gc_budget_guard_v1 import tree_bytes
    require(type(additional) is int and additional >= 0, 'Invalid output reservation')
    own = tree_bytes(ROOT) + tree_bytes(EX)
    total = tree_bytes(ROOT.parent) + tree_bytes(EX.parent)
    free = shutil.disk_usage(ROOT if ROOT.exists() else ROOT.parent).free
    if own + additional > CAP or total + additional > TOTAL_CAP or free - additional < DISK_RESERVE:
        raise RuntimeError('560-slot output budget or 20 GiB disk reserve reached')
    return {'new_bytes': own, 'global_bytes': total, 'free_bytes': free}


def _old_inputs():
    """Check the old experiment's fixed selection and sealed route/split."""
    plan = base.verify_plan()
    lock = read_json(OLD_ROOT / 'policy_lock.json')
    split = read_json(OLD_ROOT / 'split.json')
    route = OLD_ROOT / 'native_routes.jsonl.gz'
    require(lock.get('passed') is True and lock.get('selected') == SELECTED
            and lock.get('confirmation_used') is False
            and lock.get('split_sha256') == sha_file(OLD_ROOT / 'split.json'),
            'Previous 256-slot trained-transition lock is missing or changed')
    for phase in ('extract', 'explore', 'lock', 'confirm', 'report'):
        receipt = read_json(OLD_EX / (phase + '.json'))
        require(receipt.get('passed') is True and receipt.get('identity') == plan['identity'],
                'A previous sealed stage is missing or changed: ' + phase)
        if phase == 'extract':
            require(receipt.get('route_sha256') == sha_file(route) == split['route_sha256'],
                    'The original native route source changed')
        else:
            require(receipt.get('artifact_sha256') == sha_file(base._artifact(phase)),
                    'A previous sealed phase output changed: ' + phase)
    require(lock['explore_sha256'] == sha_file(OLD_ROOT / 'explore/complete.json'),
            'Previous policy lock no longer matches exploration')
    return {'old_plan_sha256': sha_file(OLD_EX / 'plan.json'),
            'lock_sha256': sha_file(OLD_ROOT / 'policy_lock.json'),
            'split_sha256': sha_file(OLD_ROOT / 'split.json'),
            'route_sha256': sha_file(route), 'selected': SELECTED,
            'source_manifest_sha256': plan['source_manifest_sha256'],
            'model_revision': plan['model_revision']}


def init():
    """Publish a small immutable plan, without loading model weights or GPU."""
    budget(4 << 20)
    old = _old_inputs()
    ROOT.mkdir(parents=True, exist_ok=True)
    EX.mkdir(parents=True, exist_ok=True)
    plan = {'schema': 'trajectory-cache-560-v1', 'sources': sources(), 'old': old,
            'policies': list(policy.POLICIES), 'fixed_selected': SELECTED,
            'no_selection_in_this_campaign': True, 'seed': base.SEED,
            'categories': list(base.CATEGORIES), 'bootstrap_draws': base.DRAW_COUNT,
            'slots': 560, 'resident_layers': [1, 2, 3], 'nonresident_layers': list(range(4, 27)),
            'resident_experts_each': 64, 'other_slots_each': 16,
            'initial_expert_payloads_excluded_from_decode': 192,
            'prefill': False, 'prefetch': False, 'cuda': False, 'real_copy_measured': False,
            'new_output_budget_bytes': CAP, 'global_limit_bytes': TOTAL_CAP,
            'disk_reserve_bytes': DISK_RESERVE}
    plan['identity'] = digest(plan)
    path = EX / 'plan.json'
    if path.exists():
        require(read_json(path) == plan, 'Existing 560-slot plan is immutable')
    else:
        atomic_json(path, plan)
    return plan


def verify_plan():
    plan = read_json(EX / 'plan.json')
    require(digest({k: v for k, v in plan.items() if k != 'identity'}) == plan['identity']
            and plan['sources'] == sources() and plan['old'] == _old_inputs(),
            '560-slot plan, source, selected policy or prior data changed')
    return plan


def _parts(lease):
    check_lease(lease)
    verify_plan()
    rows = base.read_routes(OLD_ROOT / 'native_routes.jsonl.gz')
    parts = base.partition(rows)
    old = read_json(OLD_ROOT / 'split.json')
    for name in ('train', 'explore', 'confirm'):
        require(base.identity_rows(parts[name]) == old[name], 'Prior split changed: ' + name)
    prior = policy.fit_training_prior(parts['train'])
    require(base._training_identity(prior) == old['training'], 'Prior transition table changed')
    check_lease(lease)
    return parts, prior


def _request_file(phase, row):
    name = hashlib.sha256(row['request_id'].encode()).hexdigest()[:24]
    return ROOT / phase / 'requests' / (name + '.json')


def _annotate_time(rows):
    for result in rows:
        visits = result['tokens']
        n_layers = result['physical_layers']
        count = visits // n_layers
        require(visits == count * n_layers, 'Unequal physical-layer Token counts')
        result['victim_management_us_per_decode_token'] = (
            result['victim_management_ns'] / count / 1000 if count else None)
        result['history_update_us_per_decode_token'] = (
            result['history_update_ns'] / count / 1000 if count else None)
    return rows


def _request_aggregate(records, field):
    """Request/category equal paired stats for one physical layer group."""
    rows = [r for rec in records for r in rec[field]]
    metrics = ('hit_rate', 'all_six_ready_rate', 'hits', 'misses', 'evictions',
               'victim_management_us_per_decode_token', 'history_update_us_per_decode_token')
    summary, comparisons = [], {}
    for scope in ('main', 'first_decode', 'all'):
        for name in policy.POLICIES:
            selected = [r for r in rows if r['policy'] == name and r['scope'] == scope
                        and r['hit_rate'] is not None]
            summary.append({'scope': scope, 'policy': name, 'requests': len(selected),
                            **{metric: base._category_equal(selected, metric) for metric in metrics}})
        baseline = [r for r in rows if r['policy'] == 'lru' and r['scope'] == scope
                    and r['hit_rate'] is not None]
        for name in policy.POLICIES[1:]:
            candidate = [r for r in rows if r['policy'] == name and r['scope'] == scope
                         and r['hit_rate'] is not None]
            comparisons[scope + ':' + name] = {metric: base.paired(baseline, candidate, metric)
                                                 for metric in metrics}
    return rows, summary, comparisons


def run_phase(phase, lease):
    require(phase in ('explore', 'confirm'), 'Unknown replay phase')
    parts, prior = _parts(lease)
    folder = ROOT / phase
    (folder / 'requests').mkdir(parents=True, exist_ok=True)
    records = []
    for position, row in enumerate(parts[phase]):
        check_lease(lease); budget(1 << 20)
        path = _request_file(phase, row)
        if path.exists():
            rec = read_json(path)
            require(rec['passed'] and rec['phase'] == phase and rec['position'] == position
                    and rec['input_sha256'] == digest(row)
                    and rec['record_sha256'] == digest({k: v for k, v in rec.items() if k != 'record_sha256'}),
                    'Previously committed request changed')
        else:
            order = list(policy.POLICIES)
            offset = position % len(order)
            order = order[offset:] + order[:offset]
            request_rows, nonresident_rows, layer_rows, walls = [], [], [], {}
            for name in order:
                check_lease(lease)
                started = time.perf_counter_ns()
                out = sim.replay([row], prior=prior, policies=(name,))
                walls[name] = time.perf_counter_ns() - started
                require(out['layout']['slots'] == 560
                        and out['layout']['initial_expert_payloads_not_in_decode_loads'] == 192,
                        'Unexpected cache layout')
                request_rows.extend(_annotate_time(out['request_rows']))
                nonresident_rows.extend(_annotate_time(out['nonresident_request_rows']))
                layer_rows.extend(out['layer_rows'])
            rec = {'passed': True, 'phase': phase, 'position': position, 'request_id': row['request_id'],
                   'input_sha256': digest(row), 'policy_order': order, 'sim_wall_ns': walls,
                   'request_rows': request_rows, 'nonresident_request_rows': nonresident_rows,
                   'layer_rows': layer_rows}
            rec['record_sha256'] = digest(rec)
            check_lease(lease); atomic_json(path, rec)
        records.append(rec)
        if (position + 1) % 10 == 0:
            print(json.dumps({'phase': phase, 'requests': position + 1, 'total': len(parts[phase])}), flush=True)
    check_lease(lease)
    all_rows, all_summary, all_pairs = _request_aggregate(records, 'request_rows')
    non_rows, non_summary, non_pairs = _request_aggregate(records, 'nonresident_request_rows')
    _, layers, _, layer_summary, _ = base.aggregate(records)
    for name, rows in (('all_by_request.csv', all_rows), ('nonresident_by_request.csv', non_rows),
                       ('by_layer.csv', layers), ('all_summary.csv', all_summary),
                       ('nonresident_summary.csv', non_summary), ('by_layer_summary.csv', layer_summary)):
        # The original layer aggregator encodes 256-slot capacities; use actual
        # 560 layout for the summary rather than its presentation-only default.
        if name == 'by_layer_summary.csv':
            rows = [{**item, 'capacity': sim.CAPACITIES[item['layer']]} for item in rows]
        base._csv(folder / name, rows)
    pairs = {'all_layers': all_pairs, 'nonresident_layers': non_pairs}
    target = folder / 'paired.json'
    if target.exists(): require(read_json(target) == pairs, 'Existing paired data changed')
    else: atomic_json(target, pairs)
    output_names = ('all_by_request.csv', 'nonresident_by_request.csv', 'by_layer.csv',
                    'all_summary.csv', 'nonresident_summary.csv', 'by_layer_summary.csv', 'paired.json')
    result = {'passed': True, 'phase': phase, 'requests': len(records), 'selected_before_campaign': SELECTED,
              'selection_based_on_this_phase': False, 'source_split_sha256': sha_file(OLD_ROOT / 'split.json'),
              'request_sha256': {_request_file(phase, row).name: sha_file(_request_file(phase, row))
                                  for row in parts[phase]},
              'output_sha256': {name: sha_file(folder / name) for name in output_names},
              'limitations': ['logical decode replay only; no prefill, prefetch, real GPU, transfer or latency',
                              'layers 1–3 fully resident initially; layers 4–26 cold per request',
                              'Python simulation management timings are not production costs',
                              'previously used requests; confirmation contains five per category'], 'at': now()}
    target = folder / 'complete.json'
    if target.exists():
        saved = read_json(target)
        require({k: v for k, v in saved.items() if k != 'at'} ==
                {k: v for k, v in result.items() if k != 'at'}, 'Existing completion differs')
        return saved
    atomic_json(target, result)
    return result


def report():
    old = _old_inputs()
    done = {phase: read_json(ROOT / phase / 'complete.json') for phase in ('explore', 'confirm')}
    for phase, complete in done.items():
        require(complete['passed'] and complete['selected_before_campaign'] == SELECTED
                and complete['selection_based_on_this_phase'] is False, 'Unexpected policy selection')
        for name, expected in complete['output_sha256'].items():
            require(sha_file(ROOT / phase / name) == expected, 'Phase output changed')
        for name, expected in complete['request_sha256'].items():
            require(sha_file(ROOT / phase / 'requests' / name) == expected, 'Request receipt changed')
    comparisons = {phase: read_json(ROOT / phase / 'paired.json') for phase in done}
    lines = ['真实decode轨迹：560槽分层专家缓存逻辑仿真',
             '沿用256槽实验先前锁定的 trained_transition；本轮不重新选策略。',
             '物理层1–3各64专家预先驻留；层4–26各16槽且每请求冷启动。',
             '理论初始化为192个专家载荷，未计入decode，未测实际初始化H2D次数或耗时。',
             '无prefill、无预取、无GPU推理；逻辑驻留/模拟加载不等于真实就绪/物理复制。',
             '当前层Gate已公布的Top6用于整批保护与下一Token条件查询；统计仅使用完整历史。',
             '先请求内、类别内等权，再八类等权；前一实验已用过这些请求，确认非全新样本。']
    for phase in ('explore', 'confirm'):
        for group in ('all', 'nonresident'):
            with (ROOT / phase / (group + '_summary.csv')).open(encoding='utf-8', newline='') as f:
                rows = [r for r in csv.DictReader(f) if r['scope'] == 'main']
            lines.append('\n' + phase + ' / ' + ('1–26层' if group == 'all' else '4–26层') +
                         '（排除首decode；每类别等权）：')
            lines.append('策略,有效请求,逻辑单专家命中率,每请求平均模拟缺失,模拟全6驻留比例')
            for row in rows:
                lines.append(','.join((row['policy'], row['requests'], f"{100*float(row['hit_rate']):.4f}%",
                                       f"{float(row['misses']):.3f}",
                                       f"{100*float(row['all_six_ready_rate']):.4f}%")))
            pair = comparisons[phase]['all_layers' if group == 'all' else 'nonresident_layers']['main:' + SELECTED]['hit_rate']
            lines.append('固定方案减LRU命中率差（百分点，95%CI）：' + str(
                [100*pair['difference'], 100*pair['ci95'][0], 100*pair['ci95'][1]]))
    lines.append('\n这些结果只支持本批请求的逻辑命中分析，不证明真实延迟改善。\n')
    text = '\n'.join(lines)
    text_path = ROOT / 'README.zh.txt'
    if text_path.exists():
        require(text_path.read_text(encoding='utf-8') == text, 'Existing text report differs')
    else:
        text_path.write_text(text, encoding='utf-8')
    result = {'passed': True, 'fixed_selected': SELECTED, 'previous_lock_sha256': old['lock_sha256'],
              'selection_repeated': False, 'explore_requests': done['explore']['requests'],
              'confirm_requests': done['confirm']['requests'], 'comparisons': comparisons,
              'text_report_sha256': sha_file(text_path),
              'limitations': done['confirm']['limitations'], 'at': now()}
    path = ROOT / 'report.json'
    if path.exists():
        saved = read_json(path)
        require({k: v for k, v in saved.items() if k != 'at'} ==
                {k: v for k, v in result.items() if k != 'at'}, 'Existing report differs')
        return saved
    atomic_json(path, result)
    return result


def worker(stage, lease):
    check_lease(lease); budget(2 << 20); verify_plan()
    result = run_phase(stage, lease) if stage in ('explore', 'confirm') else report()
    check_lease(lease); budget(); verify_plan()
    return result


def _artifact(stage):
    return ROOT / ('report.json' if stage == 'report' else stage + '/complete.json')


def launch(stage):
    from . import cpu_fast_pipeline as shared
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .speculating_experts import usable
    plan = verify_plan(); budget(4 << 20)
    seal = EX / (stage + '.json')
    if seal.exists():
        saved = read_json(seal)
        require(saved['passed'] and saved['identity'] == plan['identity'], 'Existing stage receipt changed')
        if stage != 'contracts':
            require(saved['artifact_sha256'] == sha_file(_artifact(stage)), 'Stage artifact changed')
        return saved
    if stage != 'contracts':
        tests = read_json(EX / 'contracts.json')
        require(tests['passed'] and tests['identity'] == plan['identity'], 'Fixed-image tests required')
        require(stage in STAGES, 'Unknown stage')
        for previous in STAGES[:STAGES.index(stage)]:
            receipt = read_json(EX / (previous + '.json'))
            require(receipt['passed'] and receipt['identity'] == plan['identity'],
                    'A previous phase is incomplete: ' + previous)
    before = sources()
    old = shared.ROOT, shared.EXECUTION, shared.space
    shared.ROOT, shared.EXECUTION, shared.space = ROOT, EX, budget
    try:
        with installed(evidence_path=EX / (stage + '_ownership.json')), shared.guarded() as guard:
            guard.RUN_LIMIT = CAP
            with cpu_monitor_type(guard.GammaBudgetMonitor)(output=ROOT, execution=EX, poll=1) as monitor:
                configure(monitor, ROOT, MODEL)
                env = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                       'OPENBLAS_NUM_THREADS=1', 'MAX_JOBS=1']
                if stage == 'contracts':
                    code = ("import sys,unittest;sys.path.insert(0,'/opt/moe/project/tests');"
                            "s=unittest.TestLoader().loadTestsFromNames(['test_trajectory_expert_cache_sim',"
                            "'test_trajectory_expert_cache_sim_560','test_trajectory_cache_560_controller']);"
                            "sys.exit(not unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful())")
                    argv = env + ['python3', '-c', code]
                else:
                    argv = env + ['python3', '-m', 'moe_am.trajectory_cache_560_controller', 'worker',
                                  '--stage', stage, '--lease', str(monitor.path)]
                attempt = run_cpu_container(monitor, argv, label='trajectory-cache-560-' + stage)
        require(usable(attempt, False) and sources() == before, 'Worker or resource release failed')
        receipt = {'passed': True, 'identity': plan['identity'], 'stage': stage, 'attempt': str(attempt),
                   'worker_sha256': sha_file(attempt / 'worker.log'),
                   'release_sha256': sha_file(attempt / 'release.json'), 'budget': budget(), 'at': now()}
        if stage != 'contracts': receipt['artifact_sha256'] = sha_file(_artifact(stage))
        atomic_json(seal, receipt)
        return receipt
    finally:
        shared.ROOT, shared.EXECUTION, shared.space = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('init', 'contracts', 'run', 'status', 'worker'))
    parser.add_argument('--stage')
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.command == 'init': result = init()
    elif args.command == 'status':
        result = {'plan': (EX / 'plan.json').exists(),
                  'stages': [stage for stage in ('contracts',) + STAGES if (EX / (stage + '.json')).exists()],
                  'budget': budget()}
    elif args.command == 'worker':
        require(args.stage in STAGES and args.lease, 'Worker requires stage and resource lease')
        result = worker(args.stage, args.lease)
    elif args.command == 'contracts': result = launch('contracts')
    else:
        if args.stage: result = launch(args.stage)
        else:
            for stage in STAGES: launch(stage)
            result = {'passed': True, 'stages': list(STAGES)}
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
