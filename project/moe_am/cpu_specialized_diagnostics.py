"""Post-campaign CPU-clock handoff diagnostics; never launches a worker.

Run only after all45 timing trials and all9 owned-resource releases are sealed.
Physical transfer metadata has no prediction generation. Attribution therefore
uses the single-prefetch-submitter FIFO and a verified per-key ordered bijection;
the prediction coordinate/generation are taken from the logical start receipt.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, now, read_json, sha_file
from .cpu_specialized_report import ROOT, ARMS, collect
from .cpu_fast_report import _percentile

SCHEDULER_KEYS = ('scheduler_waited_for_inflight_events',
                  'scheduler_failure_poll_count', 'scheduler_prefetch_submit_attempts')


def _integer(value):
    return type(value) is int and value >= 0


def distribution(values):
    return {'count': len(values), 'mean': statistics.mean(values) if values else None,
            'p50': _percentile(values, .5), 'p95': _percentile(values, .95),
            'minimum': min(values) if values else None, 'maximum': max(values) if values else None}


def analyze_trial(trial, detail):
    """Analyze already verified trial data without any GPU/CPU clock mixing."""
    rid, arm = trial['request_id'], trial['execution_arm']
    physical = defaultdict(list)
    for index, transfer in enumerate(detail['transfers']):
        if transfer['kind'] == 'prefetch':
            physical[(transfer['layer'], transfer['expert'])].append((index, transfer))
    logical, actions, problems, ready_gate = defaultdict(list), Counter(), [], []
    gate_missing = 0
    scheduler = {key: [] for key in SCHEDULER_KEYS}
    generations = set()
    for event in detail['gate_events']:
        step, target, ready = event['step'], event['target'], event['cpu_ready_ns']
        if event.get('request_id') != rid or not _integer(ready):
            raise ValueError('Invalid logical CPU-ready coordinate')
        gate = event.get('native_gate_cpu_ns')
        if _integer(gate):
            ready_gate.append((gate - ready) / 1e6)
        else:
            gate_missing += 1
        for key in SCHEDULER_KEYS:
            value = event.get(key)
            if value is not None:
                if not _integer(value):
                    raise ValueError('Invalid scheduler counter')
                scheduler[key].append(value)
        started = {int(expert): generation for expert, generation in event.get('started_generations', {}).items()}
        admitted = {int(expert): stamp for expert, stamp in event.get('admitted_ns', {}).items()}
        actual = {int(expert): action for expert, action in event['actions'].items()}
        actions.update(actual.values())
        for expert, action in actual.items():
            if action != 'started':
                continue
            generation, stamp = started.get(expert), admitted.get(expert)
            coordinate = (rid, step, target, expert, generation)
            if (not _integer(generation) or generation < 1 or not _integer(stamp)
                    or stamp < ready or coordinate in generations):
                problems.append({'key': [target, expert], 'reason': 'invalid_or_duplicate_logical_start',
                                 'coordinate': list(coordinate)})
                logical[(target, expert)].append({'invalid': True})
                continue
            generations.add(coordinate)
            logical[(target, expert)].append({'coordinate': coordinate, 'ready_ns': ready,
                                             'admitted_ns': stamp, 'gate_ns': gate})
        if set(started) != {expert for expert, action in actual.items() if action == 'started'}:
            problems.append({'key': [target], 'reason': 'started_generation_action_set_differs'})
    ready_submit, submit_gate, matched_stream = [], [], []
    matched = ambiguous_logical = ambiguous_physical = 0
    all_threads = {transfer.get('submission_thread') for group in physical.values() for _, transfer in group}
    single_submitter = len(all_threads) <= 1 and (not all_threads or None not in all_threads)
    for key in sorted(set(logical) | set(physical)):
        left = logical.get(key, [])
        right = physical.get(key, [])
        reason = None
        if not single_submitter:
            reason = 'prefetch_submitter_identity_not_single'
        elif len(left) != len(right):
            reason = 'logical_physical_count_differs'
        elif any(row.get('invalid') for row in left):
            reason = 'invalid_logical_start'
        elif any(not _integer(transfer.get('submit_ns')) for _, transfer in right):
            reason = 'invalid_physical_submit_timestamp'
        else:
            left = sorted(left, key=lambda row: row['admitted_ns'])
            right = sorted(right, key=lambda pair: pair[1]['submit_ns'])
            for index, (logical_row, (_, transfer)) in enumerate(zip(left, right)):
                stamp = transfer['submit_ns']
                # Transfer.step reflects model progress during background copy;
                # it deliberately does not participate in this correspondence.
                if (not _integer(stamp) or stamp < logical_row['admitted_ns']
                        or (index + 1 < len(left) and stamp >= left[index + 1]['admitted_ns'])
                        or (index and stamp <= right[index - 1][1]['submit_ns'])):
                    reason = 'physical_submit_outside_logical_admission_interval'
                    break
        if reason is not None:
            ambiguous_logical += len(left)
            ambiguous_physical += len(right)
            problems.append({'key': list(key), 'reason': reason,
                             'logical_count': len(left), 'physical_count': len(right)})
            continue
        for logical_row, (_, transfer) in zip(left, right):
            matched += 1
            ready_submit.append((transfer['submit_ns'] - logical_row['ready_ns']) / 1e6)
            if _integer(logical_row['gate_ns']):
                submit_gate.append((logical_row['gate_ns'] - transfer['submit_ns']) / 1e6)
            stream = transfer.get('gpu_stream_ms')
            if isinstance(stream, (int, float)) and not isinstance(stream, bool) and math.isfinite(stream) and stream >= 0:
                matched_stream.append(stream)
    inputs = (trial.get('queue') or {}).get('inputs') or {}
    return {'arm': arm, 'request_id': rid, 'round': trial['round'], 'decode_steps': trial['decode_steps'],
            'clock_domain': 'time.perf_counter_ns; same-host CPU monotonic clock',
            'logical_prediction_count': len(detail['gate_events']),
            'physical_prefetch_count': sum(map(len, physical.values())),
            'logical_started_count': sum(map(len, logical.values())),
            'matched_prefetch_count': matched, 'ambiguous_logical_count': ambiguous_logical,
            'ambiguous_physical_count': ambiguous_physical, 'missing_gate_cpu_timestamp_count': gate_missing,
            'single_prefetch_submission_thread': single_submitter,
            'actions': dict(sorted(actions.items())),
            'ready_to_physical_submit_ms': distribution(ready_submit),
            'ready_to_gate_cpu_ms': distribution(ready_gate),
            'physical_submit_to_gate_cpu_ms': distribution(submit_gate),
            'matched_prefetch_gpu_stream_ms': distribution(matched_stream),
            'd2h_submit_ms': None if inputs.get('worker_d2h_submit_ns') is None else inputs['worker_d2h_submit_ns'] / 1e6,
            'd2h_wait_ms': None if inputs.get('worker_d2h_wait_ns') is None else inputs['worker_d2h_wait_ns'] / 1e6,
            'd2h_copy_calls': inputs.get('d2h_copy_calls'),
            'scheduler_counters': {key: sum(values) if len(values) == len(detail['gate_events']) and values else None
                                   for key, values in scheduler.items()},
            'ambiguity_count': len(problems), 'ambiguity_examples': problems[:8]}


def summarize(trials):
    """Round-average per request, then request-equal summaries; no pooling arms."""
    groups = []
    for arm in ARMS:
        rows = [row for row in trials if row['arm'] == arm]
        requests = sorted({row['request_id'] for row in rows})
        per_request = []
        for rid in requests:
            part = [row for row in rows if row['request_id'] == rid]
            if len(part) != 3 or {row['round'] for row in part} != {0, 1, 2}:
                raise ValueError('Three rounds required before diagnostics aggregation')
            def optional(values):
                return statistics.mean(values) if all(value is not None for value in values) else None
            per_request.append({
                **{key: statistics.mean(row[key] for row in part) for key in ('physical_prefetch_count', 'matched_prefetch_count',
                    'ambiguous_logical_count', 'ambiguous_physical_count', 'ambiguity_count')},
                **{key: optional([row[key] for row in part]) for key in ('d2h_submit_ms', 'd2h_wait_ms', 'd2h_copy_calls')},
                **{key + '_mean': optional([row[key]['mean'] for row in part]) for key in ('ready_to_physical_submit_ms',
                    'ready_to_gate_cpu_ms', 'physical_submit_to_gate_cpu_ms', 'matched_prefetch_gpu_stream_ms')},
                **{key: optional([row['scheduler_counters'][key] for row in part]) for key in SCHEDULER_KEYS}})
        def equal(key):
            values = [row[key] for row in per_request]
            return statistics.mean(values) if values and all(value is not None for value in values) else None
        groups.append({'arm': arm, 'requests': len(requests), 'trials': len(rows),
                       **({key: equal(key) for key in per_request[0]} if per_request else {})})
    return groups


def report(root=ROOT):
    root = Path(root)
    audited = collect(root)
    if not audited['complete'] or len(audited['trials']) != 45:
        raise ValueError('Diagnostics require all45 timing trials and all9 release seals')
    trials, inputs = [], []
    for receipt in audited['verified']:
        trial = read_json(receipt['trial'])
        # Preserve the measured repetition coordinate from its directory.
        trial['round'] = int(Path(receipt['trial']).parents[1].name)
        with gzip.open(receipt['events'], 'rt') as stream:
            detail = json.load(stream)
        trials.append(analyze_trial(trial, detail))
        inputs.append(receipt)
    result = {'passed': True, 'complete': True, 'at': now(), 'trials': 45, 'release_groups': 9,
              'identity': audited['identity'], 'config_sha256': audited['config_sha256'],
              'source_sha256': sha_file(__file__), 'receipt_audit_source_sha256': sha_file(Path(__file__).with_name('cpu_specialized_report.py')),
              'groups': summarize(trials), 'by_trial': trials, 'inputs': inputs,
              'release_receipts': [{'path': str(path), 'sha256': sha_file(path)}
                  for arm in ARMS for rnd in range(3)
                  for path in [root / arm / 'timing' / ('demand' if arm == 'demand' else 'background')
                               / str(rnd) / 'release_complete.json']],
              'attribution': 'Single-submitter per-(layer,expert) strict ordered bijection, constrained by admission intervals. Generation belongs to the logical start receipt; physical records contain no generation.',
              'clock_domain': 'CPU perf_counter_ns intervals only; GPU stream elapsed_ms reported independently',
              'cancellation_scope': 'deadline_before_start/late_prediction are action labels, not proof that an expert was missing'}
    from .cpu_specialized import space
    space(1 << 20)
    out = root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    lines = ['# CPU后台预测交接诊断', '',
        '仅在45次正式请求和9组资源释放全部封存后生成。CPU就绪、提交与Gate边界均使用同主机CPU单调时钟；GPU复制区间独立展示，不与CPU绝对时钟相减。', '',
        '| 方法 | 实际预取/请求 | 可靠匹配/请求 | 就绪→物理H2D提交ms | 就绪→Gate CPU ms | D2H提交/等待ms |',
        '|---|---:|---:|---:|---:|---:|']
    def number(value):
        return '未测' if value is None else f'{value:.3f}'
    for row in result['groups']:
        lines.append(f"| {row['arm']} | {number(row['physical_prefetch_count'])} | {number(row['matched_prefetch_count'])} | {number(row['ready_to_physical_submit_ms_mean'])} | {number(row['ready_to_gate_cpu_ms_mean'])} | {number(row['d2h_submit_ms'])}/{number(row['d2h_wait_ms'])} |")
    lines.extend(['', '物理记录没有generation，按单个后台预取提交者的同层同专家顺序，结合admitted_ns区间核对；数量或时间边界不符的整组标为歧义，排除其交接延迟。物理metadata.step是复制时模型进度，不能代替预测Token位置。',
        '物理H2D提交指主机将复制加入流队列，不等于GPU复制开始；同一H2D流中的在先真实需求仍排在前面。',
        'ready→Gate为正表示CPU预测结果先于Gate CPU标记；它不是GPU真实可搬运窗口，也不保证专家已到位。deadline_before_start、late_prediction仅保留原动作含义，不统称为缓存缺失。',
        '平均值先请求内平均三轮，再对固定5请求等权；逐次分布及歧义例子保留在JSON。参考组没有新增scheduler／D2H计数器时保留未测。'])
    atomic_json(out / 'diagnostics.json', result)
    (out / 'diagnostics.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    value = report(args.root)
    print(json.dumps({key: item for key, item in value.items() if key not in ('inputs', 'by_trial')}, ensure_ascii=False))
