"""Small post-hoc tables for validation-selected FIFO capacities and live trials.

Only completed receipts are consumed.  This module never loads a model or
starts an experiment; absent stages remain explicitly unmeasured.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
ARMS = ('demand', 'coarse', 'fifo')
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 17
REPRODUCE_COMMAND = 'python3 -m moe_am.fifo_capacity_resume run'
METRIC_DEFINITIONS = {
    'useful_prefetch_ready_accesses': '需求获取时已就绪且有prefetch_origin的预取访问；含后续Token复用。不是严格native Gate前完成数，也不全是本Token预测命中。',
    'prefetch_inflight_used_accesses': '真实需求获取时仍在途、随后实际用到预取复制的访问次数；不是不同物理复制数。',
    'states_at_owner_ingest': '后台每个专家实际admission时最后观察到的状态；不是CPU预测结果刚就绪时的统一快照。',
    'ready_counts_unit': '访问次数；不同专家或物理复制次数另列，不解释为独立请求比例。',
}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def _csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _write(path, rows):
    path = Path(path); rows = list(rows); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _value(value):
    if value is None or value == '':
        return None
    result = float(value)
    _need(math.isfinite(result), 'Nonfinite value in completed report evidence')
    return result


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * p; lo = int(x); hi = min(lo + 1, len(values) - 1)
    return values[lo] + (x - lo) * (values[hi] - values[lo])


def paired_bootstrap(a, b, *, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    _need(len(a) == len(b) and bool(a), 'Bootstrap needs matched nonempty requests')
    delta = [float(y) - float(x) for x, y in zip(a, b)]
    _need(all(math.isfinite(d) for d in delta), 'Bootstrap request delta is nonfinite')
    generator = random.Random(seed); n = len(delta)
    draws = [sum(delta[generator.randrange(n)] for _ in range(n)) / n for _ in range(replicates)]
    return {'delta': statistics.mean(delta), 'ci95_low': _quantile(draws, .025),
            'ci95_high': _quantile(draws, .975), 'paired_requests': n,
            'bootstrap_replicates': replicates, 'bootstrap_seed': seed,
            'sampling_unit': 'whole_request; same resampled indices for both methods'}


def retained_gain(candidate, coarse, full):
    denominator = full - coarse
    return (candidate - coarse) / denominator if denominator != 0 else None


def _sealed(path, inputs):
    path = Path(path); proof = _read(path)
    _need(proof.get('passed') is True, 'Existing stage receipt is not passed: ' + str(path))
    inputs[str(path)] = _sha(path)
    for name, expected in proof.get('outputs', {}).items():
        expected = expected['sha256'] if isinstance(expected, dict) else expected
        actual = path.parent / name
        _need(_sha(actual) == expected, 'Sealed report input changed: ' + str(actual))
        inputs[str(actual)] = expected
    return proof


def _quality(root, proof, inputs):
    from .fine_evidence_summary import pair_quality
    streams = {}
    for key, entry in proof['streams'].items():
        path = Path(entry['path'])
        _need(_sha(path) == entry['sha256'], 'Test stream receipt changed')
        stream = _sealed(path, inputs)
        _need(stream['requests'] == 200, 'Quality requires the complete200 requests')
        streams[key] = _csv(path.parent / 'accuracy_by_request_layer.csv')
    paired, requests, overview = [], [], []
    for seed in (17, 23):
        full_pairs, _ = pair_quality(streams[f'{seed}/0'], streams[f'{seed}/1024'], seed=seed)
        full_gain = {(r['scope'], r['view'], r['group'], r['metric']): r['delta_b_minus_a'] for r in full_pairs}
        for capacity in (64, 256):
            for reference in (0, 1024):
                rows, details = pair_quality(streams[f'{seed}/{reference}'], streams[f'{seed}/{capacity}'], seed=seed)
                for detail in details:
                    requests.append(dict(detail, capacity=capacity, reference_capacity=reference))
                for row in rows:
                    result = dict(row, capacity=capacity, reference_capacity=reference,
                                  quality_population='same200_requests_in_both_orders; not400_independent')
                    if row['view'] == 'all':
                        part = sorted((r for r in details if r['scope'] == row['scope']), key=lambda r: r['request_id'])
                        ci = paired_bootstrap([r['a_' + row['metric']] for r in part],
                                              [r['b_' + row['metric']] for r in part])
                        result.update(ci95_low=ci['ci95_low'], ci95_high=ci['ci95_high'],
                                      bootstrap_replicates=ci['bootstrap_replicates'], bootstrap_seed=ci['bootstrap_seed'])
                    if reference == 0:
                        denominator = full_gain[row['scope'], row['view'], row['group'], row['metric']]
                        result['gain_retained_vs_1024'] = row['delta_b_minus_a'] / denominator if denominator != 0 else None
                        result['gain_retained_reason'] = 'unclamped signed ratio' if denominator != 0 else 'undefined:1024 gain equals zero'
                    paired.append(result)
                    if row['view'] == 'all':
                        overview.append(result)
    return paired, requests, overview


def group_repeated_trials(trials, *, group_key, metrics, expected_requests=5, rounds=3):
    """Trial counts and decode lengths never become statistical weights."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in trials:
        group, rid, turn = row[group_key], row['request_id'], int(row['round'])
        _need(turn not in groups[group][rid], 'Duplicate request/repeat identity')
        groups[group][rid][turn] = row
    summary, requests = [], []
    for group, by_request in sorted(groups.items()):
        _need(len(by_request) == expected_requests and all(set(part) == set(range(rounds)) for part in by_request.values()),
              'Incomplete fixed-request repeated timing panel')
        detail = []
        for rid, repeats in sorted(by_request.items()):
            record = {group_key: group, 'request_id': rid, 'rounds': rounds}
            for metric in metrics:
                record[metric] = _mean(row.get(metric) for row in repeats.values())
            requests.append(record); detail.append(record)
        result = {group_key: group, 'requests': expected_requests, 'rounds': rounds,
                  'trials': expected_requests * rounds, 'weighting': 'repeats_within_request_then_requests_equal'}
        for metric in metrics:
            result[metric] = _mean(row[metric] for row in detail)
            values = [r.get(metric) for part in by_request.values() for r in part.values() if r.get(metric) is not None]
            result[metric + '_minimum'] = min(values) if values else None
            result[metric + '_maximum'] = max(values) if values else None
        summary.append(result)
    return summary, requests


def request_comparisons(requests, group_key, references, metrics):
    grouped = defaultdict(dict)
    for row in requests:
        grouped[row[group_key]][row['request_id']] = row
    results = []
    for candidate, reference in references:
        _need(set(grouped[candidate]) == set(grouped[reference]), 'Timing methods have different request IDs')
        ids = sorted(grouped[candidate])
        for metric in metrics:
            selected = [rid for rid in ids if grouped[candidate][rid].get(metric) is not None
                        and grouped[reference][rid].get(metric) is not None]
            if not selected:
                continue
            a = [grouped[reference][rid][metric] for rid in selected]
            b = [grouped[candidate][rid][metric] for rid in selected]
            results.append({'candidate': candidate, 'reference': reference, 'metric': metric,
                'reference_mean': statistics.mean(a), 'candidate_mean': statistics.mean(b), **paired_bootstrap(a, b)})
    return results


def _cpu(root, proof, inputs):
    from .fine_evidence_summary import trial_statistics
    trials = []; distributions = defaultdict(lambda: {'prediction': [], 'token': []})
    for path in sorted((root / 'benchmark/trials').glob('*/complete.json')):
        raw = _sealed(path, inputs)
        key = f'{raw["request_id"]}/{raw["round"]}/{raw["capacity"]}'
        _need(_sha(path) == proof['trial_receipts'][key], 'CPU trial is outside the completed benchmark')
        event_rows, token_rows = _csv(path.parent / 'events.csv'), _csv(path.parent / 'tokens.csv')
        row = trial_statistics(raw, event_rows, token_rows)
        row['capacity'] = raw['capacity']; trials.append(row)
        distributions[raw['capacity']]['prediction'].extend(float(r['cpu_ready_us']) for r in event_rows)
        distributions[raw['capacity']]['token'].extend(float(r['token_prediction_and_maintenance_us']) for r in token_rows)
    _need(len(trials) == 60, 'CPU benchmark needs all60 trials')
    metrics = ('cpu_ready_us', 'token_wall_us', 'maintenance_us', 'request_replay_ms',
        'before_rss_bytes', 'after_rss_bytes', 'before_pss_bytes', 'after_pss_bytes',
        'before_peak_rss_bytes', 'after_peak_rss_bytes', 'fine_preallocated_payload_bytes',
        'known_array_storage_bytes', 'metadata_python_bytes_estimate')
    summary, requests = group_repeated_trials(trials, group_key='capacity', metrics=metrics)
    for row in summary:
        for name, values in distributions[row['capacity']].items():
            row[name + '_pooled_p50_us'] = _quantile(values, .5)
            row[name + '_pooled_p95_us'] = _quantile(values, .95)
        row['quantile_scope'] = 'descriptive pooled event/Token quantiles; CI still uses whole requests'
    comparisons = request_comparisons(requests, 'capacity', [(c, 0) for c in (64, 256, 1024)],
                                      ('cpu_ready_us', 'token_wall_us', 'maintenance_us', 'request_replay_ms'))
    return summary, requests, comparisons


def flatten_gpu_trial(raw, detail):
    count = raw['counts']; transfers = detail['transfers']; steps = int(raw['decode_steps'])
    decode_ms = _value(raw['decode_ms'])
    row = {'request_id': raw['request_id'], 'arm': raw['arm'], 'round': int(raw['round']),
           'decode_steps': steps, **{name: _value(raw.get(name)) for name in
               ('request_ms', 'text_ready_ms', 'tail_drain_ms', 'prefill_ms', 'decode_ms', 'prefix_restore_s',
                'gpu_allocated_bytes', 'gpu_reserved_bytes', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes',
                'sampled_device_peak_since_worker_start_bytes')},
           'decode_ms_per_token': decode_ms / steps if steps else None,
           'decode_tokens_per_second': steps * 1000 / decode_ms if steps and decode_ms else None}
    for name in ('decode_expert_accesses', 'decode_ready_hits', 'decode_inflight_accesses', 'decode_missing_accesses',
                 'useful_prefetch_ready_accesses', 'prefetch_inflight_used_accesses', 'critical_acquire_wall_ms',
                 'model_decode_transfer_synchronize_wall_ms', 'model_decode_transfer_synchronize_calls',
                 'physical_demand_transfers', 'physical_prefetch_transfers', 'physical_transfer_bytes', 'decode_different_experts'):
        row[name] = _value(count.get(name))
    _need(count['decode_expert_accesses'] == count['decode_ready_hits'] + count['decode_inflight_accesses'] + count['decode_missing_accesses'],
          'GPU ready/inflight/missing counts do not reconcile')
    decode = [r for r in transfers if r['phase'] == 'decode']
    row['decode_physical_demand_transfers'] = sum(r['kind'] == 'demand' for r in decode)
    row['decode_physical_prefetch_transfers'] = sum(r['kind'] == 'prefetch' for r in decode)
    row['decode_physical_transfers'] = len(decode)
    row['decode_h2d_gpu_stream_ms'] = (sum(float(r['gpu_stream_ms']) for r in decode)
        if all(r.get('gpu_stream_ms') is not None for r in decode) else None)
    row['all_h2d_gpu_stream_ms'] = (sum(float(r['gpu_stream_ms']) for r in transfers)
        if all(r.get('gpu_stream_ms') is not None for r in transfers) else None)
    for source, name in [('VmRSS_bytes', 'cpu_rss_bytes'), ('Pss_bytes', 'cpu_pss_bytes'), ('VmHWM_bytes', 'cpu_process_cumulative_peak_rss_bytes')]:
        row[name] = _value(raw.get('cpu_memory', {}).get(source))
    return row


def _gpu(root, proof, inputs):
    base = root / 'gpu/request'; trials = []
    _need(proof['trials'] == 45 and proof.get('resources_closed') is True, 'GPU formal stage is incomplete')
    receipt_fingerprints = {json.dumps(r, sort_keys=True) for r in proof['trial_receipts']}
    for path in sorted(base.glob('round*/*/*/complete.json')):
        seal = _sealed(path, inputs)
        _need(json.dumps(seal, sort_keys=True) in receipt_fingerprints, 'GPU trial is not in the formal stage receipt')
        trial_path, detail_path = path.parent / 'trial.json', path.parent / 'events.json.gz'
        _need(_sha(trial_path) == seal['trial_sha256'] and _sha(detail_path) == seal['events_sha256'], 'GPU trial/detail changed')
        inputs[str(trial_path)] = seal['trial_sha256']; inputs[str(detail_path)] = seal['events_sha256']
        raw = _read(trial_path)
        with gzip.open(detail_path, 'rt', encoding='utf-8') as stream:
            detail = json.load(stream)
        trials.append(flatten_gpu_trial(raw, detail))
    _need(len(trials) == 45, 'GPU report needs45 actual trials')
    metrics = tuple(k for k in trials[0] if k not in ('arm', 'round', 'request_id'))
    summary, requests = group_repeated_trials(trials, group_key='arm', metrics=metrics)
    _need({r['arm'] for r in summary} == set(ARMS), 'GPU comparison omits an arm')
    comparisons = request_comparisons(requests, 'arm', [('coarse', 'demand'), ('fifo', 'demand'), ('fifo', 'coarse')],
        ('request_ms', 'decode_ms_per_token', 'decode_tokens_per_second', 'text_ready_ms', 'tail_drain_ms',
         'model_decode_transfer_synchronize_wall_ms', 'critical_acquire_wall_ms'))
    setup_path = base / 'setup.json'; inputs[str(setup_path)] = _sha(setup_path)
    return summary, requests, comparisons


def _fmt(value, digits=3):
    return '未测/未定义' if value is None else f'{value:.{digits}f}'


def _markdown(validation, quality, cpu, gpu, missing, selection, recovery=None, gpu_recovery=None, implementation=None,
              exit_reconciliations=()):
    lines = ['本报告仅复用本轮已完成的真实结果；缺失阶段不补旧数字。', '',
        f"验证集选择的FIFO容量：{selection.get('chosen_capacity', '尚未选择')}。选择依据：{selection.get('reason', '尚未封存')}。", '',
        '验证质量与存储：', '', '| FIFO容量 | Recall@6 | 完整命中率 | 细库payload MB | 非支配 |', '|---:|---:|---:|---:|---|']
    for r in validation:
        lines.append(f"| {r['capacity']} | {100*float(r['recall_at6']):.4f}% | {100*float(r['exact_set']):.4f}% | {int(r['fine_payload_bytes'])/1e6:.3f} | {r['nondominated']} |")
    lines += ['', '独立测试集：同一200题使用两种顺序，不能算400个独立请求；主集排除首decode，首步在CSV单列。', '',
        '| 顺序 | FIFO容量 | 主集Recall@6 | 完整命中率 | 相对粗库Recall增益 pp | 保留1024容量增益比例 |', '|---:|---:|---:|---:|---:|---:|']
    for seed in (17, 23):
        for count in (64, 256):
            selected = [r for r in quality if r['seed'] == seed and r['capacity'] == count and r['reference_capacity'] == 0 and r['scope'] == 'main']
            if selected:
                a = next(r for r in selected if r['metric'] == 'recall_at6'); b = next(r for r in selected if r['metric'] == 'exact_set')
                lines.append(f"| {seed} | {count} | {a['b']*100:.4f}% | {b['b']*100:.4f}% | {a['delta_pp']:+.4f} | {_fmt(a.get('gain_retained_vs_1024'))} |")
    lines += ['', '增益保留比例=(小容量−粗库)/(1024−粗库)，不截断到0–1；分母为0时未定义。质量区间按整请求配对bootstrap2000次，seed17；逐层/逐类为点估计，不能把Token或层当独立样本。', '',
        'CPU回放：固定5题各3轮，先题内平均再5题等权，包含历史维护；不是模型decode耗时。', '',
        '| FIFO容量 | 单次CPU-ready μs | 独立每Token ms | 维护 μs/Token | 请求回放 ms | RSS/PSS MiB（请求后） | 细库payload MB |', '|---:|---:|---:|---:|---:|---:|---:|']
    for r in cpu:
        lines.append(f"| {r['capacity']} | {_fmt(r.get('cpu_ready_us'))} | {_fmt(r.get('token_wall_us')/1000 if r.get('token_wall_us') is not None else None)} | "
            f"{_fmt(r.get('maintenance_us'))} | {_fmt(r.get('request_replay_ms'))} | {_fmt(r.get('after_rss_bytes')/(1<<20))}/{_fmt(r.get('after_pss_bytes')/(1<<20))} | {r['fine_preallocated_payload_bytes']/1e6:.3f} |")
    lines += ['', 'CPU RSS/PSS取同轮实际快照。数组storage与进程总内存分别报告；CPU累计峰值不代表独立方法峰值。', '',
        '真实GPU三组请求：同一5题各3轮，专家缓存和预取预算固定。', '',
        '| 方法 | 完整请求 ms | decode ms/Token | decode Token/s | 主线程传输同步等待 ms | 含协调的acquire ms | 尾排空 ms |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in gpu:
        lines.append('| ' + r['arm'] + ' | ' + ' | '.join(_fmt(r.get(k)) for k in ('request_ms', 'decode_ms_per_token', 'decode_tokens_per_second',
            'model_decode_transfer_synchronize_wall_ms', 'critical_acquire_wall_ms', 'tail_drain_ms')) + ' |')
    lines += ['', 'GPU stream复制计时与模型线程同步墙钟分别保存，不能相加或把inclusive acquire都称为纯搬运等待。'
        '总搬运含prefill，decode搬运另列；ready/inflight/missing互斥计数，有用预取与实际复制数量分别报告。'
        'setup、预热、前缀恢复和连续墙钟单列，不能用CPU回放推断GPU加速。'
        'GPU三组保留共同粗库、历史及输入驻留资源，按需组不是最低RAM部署基线；采样显存峰值不是瞬时硬隔离。', '',
        'GPU各独立样本的FIFO从各自真实seed17前缀恢复。prepare/prefix_restore在请求计时外单列，'
        '这是本轮配对样本初始化，不能解释成线上每请求必须重建历史，也不能从整轮墙钟中省略。'
        '专家缓存每请求仅清空逻辑状态，再由prefill自然填充。表中decode Token/s只对应实测decode区间，'
        '不是含setup、恢复、检查和尾部排空的连续墙钟吞吐。', '',
        '预取计数口径：useful_prefetch_ready_accesses称为“需求获取时已就绪的预取访问”，'
        '条件是真实专家acquire前已ready且有prefetch_origin，包含后来Token复用；'
        '它不证明复制在native Gate之前完成，也不全等于本Token预测命中。'
        'prefetch_inflight_used_accesses是“需求获取时在途、实际用到预取复制的访问”，不是不同复制数。'
        'states_at_owner_ingest是后台逐专家实际admission时最后观察，非CPU预测结果刚就绪的统一快照。'
        '这些是访问次数，不能称为严格Gate按时率或独立请求比例。', '',
        '复现与恢复入口：', '', '```bash', REPRODUCE_COMMAND, '```', '',
        '原科学入口没有前缀JSON序列化及GPU控制恢复适配，当前默认使用上述独立操作性入口；'
        '预测数学、历史容量与原科学源码绑定保持不变。']
    lines += ['', '操作性告警与恢复附录：']
    if recovery and recovery.get('observed'):
        lines += ['', f"操作性恢复收据记录一次前缀metadata tuple/list序列化异常；已完成的{recovery['preserved_completed_requests']}个请求产物保留，"
            '前缀科学状态与检查点完全一致。验证阶段及这批已提交请求未重算，后续从检查点继续。'
            '恢复模块的source binding独立保存，不替换原科学source binding；对应收据SHA见recovery_scope.json。']
    if gpu_recovery and gpu_recovery.get('observed'):
        lines += ['', 'GPU首次尝试存在控制路径超时和收尾异常，不能视为正常无故障运行。']
        if gpu_recovery.get('reconciliation_passed') and gpu_recovery.get('original_released') is False:
            lines += ['原释放收据保持released:false，未被改写为成功；随后独立只读核对确认对应容器已退出、Pid=0、非OOM，'
                      '旧进程消失且新NVML结果为空。它是独立释放复核，不是改写原失败记录。']
        else:
            lines += ['原释放收据或独立释放复核尚未全部核到，本部分不宣布释放成功。']
        lines += [
            '操作性适配仅取消运行期重复NVML查询，复用原共享平台监控；PID/cgroup身份检查及最终NVML释放检查保留。'
            'CPU科学阶段不重测，操作性源码SHA、原告警及新观察收据见gpu_recovery_scope.json。']
        audit = gpu_recovery.get('initial_CPU_key_audit', {})
        if audit:
            lines += ['', f"GPU启动前CPU实值核查{audit.get('events')}事件已通过。"
                f"查询键存在{audit.get('different_key_scalars')}个标量差异，最大绝对差{audit.get('max_key_absolute_difference')}；"
                '没有据此宣称键逐位一致，候选、预测状态及Top-6集合变化数分别记录为'
                f"{audit.get('candidate_changes')}/{audit.get('state_changes')}/{audit.get('Top6_set_changes')}。"]
    if implementation and implementation.get('observed'):
        lines += ['', '随后另一轮已完成模型初始化，但Pure/demand路径误注册预取专用early hook，'
            '首次decode调用不存在的close_early而抛出AttributeError。这是独立的接入实现错误，'
            '与前一次初始化期间的NVML控制超时分开记录，不能统称为“无数值问题”。'
            '修复仅对非demand组注册这25个hook；预取worker、检索核心及已完成CPU科学结果保持原样。'
            '该失败尝试没有提交GPU试次，不能当作通过smoke或性能测量。'
            '修复前后源码、差异和独立释放复核SHA见implementation_recovery_scope.json。']
        if implementation.get('release_reconciled'):
            lines += ['这次独立释放复核记录退出码1、非OOM、Pid=0、旧进程消失及NVML为空；'
                      '原released:false仍保留，不以新复核覆盖旧释放失败收据。']
    for evidence in exit_reconciliations:
        lines += ['', f"{evidence['phase']}阶段的科学测量通过（{evidence['verified_trial_receipts']}份已提交试次收据），"
            '但退出监控发生时序竞争告警。原attempt.passed=false及RuntimeError记录保留；'
            '独立核对worker退出码0、非OOM、Pid=0，原release已为released:true、最终NVML释放验证通过且无剩余GPU进程。'
            '这是“科学测量通过＋退出监控告警经资源验证”，没有重跑已封存试次。'
            '它与前两次未完成科学测量的失败尝试分开，正式性能表不混入那些失败尝试。'
            '对应SHA见exit_reconciliation_scope.json。']
    if missing:
        lines += ['', '尚未测得：' + '；'.join(f'{k}：{reason}' for k, reason in missing.items()) + '。']
    return '\n'.join(lines) + '\n'


def _recovery_scope(root, inputs):
    execution = root.parent.parent / 'execution' / root.name
    folder = execution / 'prefix_serialization_recovery'
    before, binding = folder / 'before_recovery.json', folder / 'binding.json'
    if not before.exists():
        return {'observed': False, 'reason': 'No recovery provenance receipt found', 'command': REPRODUCE_COMMAND}
    value = _read(before)
    _need(value.get('passed') and value.get('prefix_scientific_state_exactly_matches_checkpoint') is True,
          'Prefix recovery provenance is not verified')
    count = value['unchanged_completed_requests']
    _need(count == len(value['receipts']), 'Preserved request receipt count differs')
    inputs[str(before)] = _sha(before)
    result = {'observed': True, 'command': REPRODUCE_COMMAND, 'preserved_completed_requests': count,
        'before_recovery_path': str(before), 'before_recovery_sha256': _sha(before),
        'prefix_scientific_state_exactly_matches_checkpoint': True,
        'validation_phase_receipt_sha256': value['validation_phase_receipt_sha256'],
        'scope': 'One metadata JSON tuple/list idempotence fix; no scientific replay/source change'}
    if binding.exists():
        operation = _read(binding)
        _need(operation.get('original_sources_unchanged') is True and operation.get('resume_completed_requests') is True,
              'Recovery operation changed its declared scope')
        inputs[str(binding)] = _sha(binding)
        result.update(operation_binding_path=str(binding), operation_binding_sha256=_sha(binding),
                      operation_source_sha256=operation['source_sha256'], scientific_binding_separate=True)
    return result


def _gpu_recovery_scope(root, inputs):
    execution = root.parent.parent / 'execution' / root.name
    folder = execution / 'gpu_launch_recovery'
    operation_path, reconciled_path = folder / 'operation.json', folder / 'release_reconciled.json'
    if not operation_path.exists() and not reconciled_path.exists():
        return {'observed': False, 'reason': 'No GPU control recovery receipts found'}
    result = {'observed': True, 'original_attempt_failure_preserved': True, 'receipts': {}}
    for name in ('operation.json', 'release_reconciled.json', 'control_observations.json',
                 'initial_online_key_audit.json', 'retired_gpu_inflight_or_unknown.json'):
        path = folder / name
        if not path.exists():
            result['receipts'][name] = {'measured': False, 'reason': 'Not yet available'}
            continue
        value = _read(path); inputs[str(path)] = _sha(path)
        result['receipts'][name] = {'path': str(path), 'sha256': _sha(path), 'measured': True}
        if name == 'operation.json':
            result.update(operation_sources=value['sources'], numerical_sources_changed=value['numerical_sources_changed'],
                          platform_guard_unchanged=value['platform_guard_unchanged'], operation_scope=value['scope'])
        elif name == 'release_reconciled.json':
            _need(value.get('passed') and value.get('original_release_overwritten') is False,
                  'Independent release reconciliation must not rewrite the original result')
            result.update(reconciliation_passed=True, original_release_overwritten=False,
                container_id=value['container_id'], terminal=value['terminal'],
                fresh_NVML_processes=value['fresh_NVML_processes'],
                prior_pids_confirmed_absent=value['prior_controller_client_GPU_pids_absent'])
            for original in (execution / 'guard/attempts').glob('*/release.json'):
                release = _read(original)
                if release.get('container_id') != value['container_id']:
                    continue
                inputs[str(original)] = _sha(original)
                result.update(original_release_path=str(original), original_release_sha256=_sha(original),
                    original_released=release['released'], earlier_failure=release.get('earlier_failure'),
                    original_release_errors=release.get('errors'), original_gpu_release=release.get('gpu_release'))
        elif name == 'control_observations.json':
            result['control_observations'] = value
        elif name == 'initial_online_key_audit.json':
            _need(value.get('passed') and value.get('CUDA_initialized') is False,
                  'Recorded initial CPU key audit did not pass')
            result['initial_CPU_key_audit'] = value['totals']
            result['online_keys_bitwise_equal_saved_fullbatch'] = value['online_keys_bitwise_equal_saved_fullbatch']
    return result


def _implementation_scope(root, inputs):
    execution = root.parent.parent / 'execution' / root.name
    folder = execution / 'gpu_implementation_fix'
    if not folder.exists():
        return {'observed': False, 'reason': 'No GPU implementation-fix provenance found'}
    result = {'observed': True, 'classification': 'Pure/demand prediction-hook API integration error', 'receipts': {}}
    for name in ('before.json', 'applied.json', 'release_reconciled.json',
                 'secondrelease_reconciled.json', 'second_release_reconciled.json',
                 'initial_control_observations.json', 'retired_gpu_inflight_or_unknown.json'):
        path = folder / name
        if not path.exists():
            continue
        value = _read(path); inputs[str(path)] = _sha(path)
        result['receipts'][name] = {'path': str(path), 'sha256': _sha(path)}
        if name == 'before.json':
            result['before_sources'] = value.get('files', [])
            result['reason'] = value.get('reason')
        elif name == 'applied.json':
            _need(value.get('passed') is True, 'GPU implementation fix is not recorded as applied')
            patch = Path(value['patch'])
            _need(_sha(patch) == value['patch_sha256'], 'GPU implementation patch changed')
            inputs[str(patch)] = value['patch_sha256']
            result.update(applied_sources=value['files'], change=value['change'],
                patch_path=str(patch), patch_sha256=value['patch_sha256'],
                host_tests=value.get('host_tests'), GPU_worker_and_core_unchanged=value.get('GPU_worker_and_core_unchanged'))
        elif 'release_reconciled' in name or name == 'secondrelease_reconciled.json':
            _need(value.get('passed') and value.get('original_release_unchanged') is True,
                  'Second release proof must preserve the original failed release record')
            result.update(release_reconciled=True, terminal=value['terminal'], container_id=value['container_id'],
                original_release_unchanged=True, committed_GPU_trials=value['committed_trials'],
                scientific_smoke_passed=value['scientific_smoke_passed'], worker_failure=value['worker_failure'],
                old_pids_absent=value['old_pids_absent'], fresh_NVML_processes=value['fresh_NVML_processes'])
            for original in (execution / 'guard/attempts').glob('*/release.json'):
                release = _read(original)
                if release.get('container_id') == value['container_id']:
                    inputs[str(original)] = _sha(original)
                    result.update(original_release_path=str(original), original_release_sha256=_sha(original),
                                  original_released=release['released'], original_release_errors=release.get('errors'))
    return result


def _exit_reconciliations(root, inputs):
    execution = root.parent.parent / 'execution' / root.name
    results = []
    for phase in ('smoke', 'request'):
        folder = execution / 'gpu_exit_reconciliation' / phase
        path = folder / 'complete.json'
        if not path.exists():
            continue
        value = _read(path)
        _need(value.get('passed') is True and value.get('control_reconciled') is True
              and value['phase'] == phase, 'GPU exit reconciliation is not accepted')
        inputs[str(path)] = _sha(path)
        attempt = Path(value['attempt'])
        checked = {}
        for name, field in [('complete.json', 'original_attempt_complete_sha256'), ('release.json', 'release_sha256'),
                            ('terminal.json', 'terminal_sha256')]:
            source = attempt / name
            _need(_sha(source) == value[field], 'Original exit evidence changed')
            inputs[str(source)] = value[field]; checked[name] = _read(source)
        worker = root / 'phases' / (phase + '.json')
        _need(_sha(worker) == value['output_sha256'] and _read(worker).get('passed') is True,
              'Scientific phase output is not the sealed passed measurement')
        inputs[str(worker)] = value['output_sha256']
        control = folder / 'control_observations.json'
        _need(_sha(control) == value['control_evidence_sha256'], 'Exit observation evidence changed')
        inputs[str(control)] = value['control_evidence_sha256']
        terminal, release = checked['terminal.json'], checked['release.json']
        _need(terminal['ExitCode'] == 0 and terminal['OOMKilled'] is False and terminal['Pid'] == 0
              and terminal['Running'] is False and release['released'] is True
              and release['gpu_release']['verified'] is True and release['gpu_release']['remaining_owned_gpu'] == [],
              'Scientific success is not accompanied by verified final resource release')
        count = 0
        for name, mapping in value.items():
            if name.endswith('_trial_receipts') and isinstance(mapping, dict):
                for trial_path, expected in mapping.items():
                    _need(_sha(trial_path) == expected, 'Reconciled scientific trial changed')
                    inputs[str(trial_path)] = expected; count += 1
        results.append({'phase': phase, 'path': str(path), 'sha256': _sha(path),
            'scientific_measurement_passed': True, 'verified_trial_receipts': count,
            'original_attempt_passed': checked['complete.json']['passed'],
            'original_failure': checked['complete.json'].get('failure'),
            'original_attempt_complete_sha256': value['original_attempt_complete_sha256'],
            'original_release_passed': release['released'], 'final_GPU_release_verified': release['gpu_release']['verified'],
            'terminal': terminal, 'control_reconciled': True, 'warning': value.get('warning'),
            'failed_attempts_included_in_performance': False})
    return results


def report(root=ROOT):
    root = Path(root); output = root / 'report'; inputs, stages, missing = {}, {}, {}
    for name, relative in [('validation', 'validation/complete.json'), ('test', 'test/complete.json'),
                           ('benchmark', 'benchmark/complete.json'), ('gpu_smoke', 'gpu/smoke/complete.json'),
                           ('gpu_request', 'gpu/request/complete.json')]:
        path = root / relative
        if path.exists():
            stages[name] = _sealed(path, inputs)
        else:
            missing[name] = 'No completed actual stage receipt; not measured'
    validation, quality_rows, quality_requests, quality_overview = [], [], [], []
    cpu, cpu_requests, cpu_pairs, gpu, gpu_requests, gpu_pairs = [], [], [], [], [], []
    if 'validation' in stages:
        validation = _csv(root / 'validation/candidates.csv')
    selection = {}
    if (root / 'selection.json').exists():
        selection = _read(root / 'selection.json'); inputs[str(root / 'selection.json')] = _sha(root / 'selection.json')
    if 'test' in stages:
        quality_rows, quality_requests, quality_overview = _quality(root, stages['test'], inputs)
    if 'benchmark' in stages:
        cpu, cpu_requests, cpu_pairs = _cpu(root, stages['benchmark'], inputs)
    if 'gpu_request' in stages:
        gpu, gpu_requests, gpu_pairs = _gpu(root, stages['gpu_request'], inputs)
    recovery = _recovery_scope(root, inputs); gpu_recovery = _gpu_recovery_scope(root, inputs)
    implementation = _implementation_scope(root, inputs)
    exit_reconciliations = _exit_reconciliations(root, inputs)
    output.mkdir(parents=True, exist_ok=True)
    tables = {'validation_candidates.csv': validation, 'quality_paired.csv': quality_rows,
        'quality_by_request.csv': quality_requests, 'cpu_summary.csv': cpu,
        'cpu_by_request.csv': cpu_requests, 'cpu_paired.csv': cpu_pairs,
        'gpu_summary.csv': gpu, 'gpu_by_request.csv': gpu_requests, 'gpu_paired.csv': gpu_pairs}
    for name, rows in tables.items():
        _write(output / name, rows)
    setup = {name: {k: value.get(k) for k in ('setup_s', 'warmups', 'continuous_wall_s', 'worker_wall_s',
                                             'bank_load_s', 'legacy_prefix_construction_s', 'wall_s')}
             for name, value in stages.items() if name in ('benchmark', 'gpu_request', 'gpu_smoke')}
    (output / 'setup_and_scope.json').write_text(json.dumps(dict(setup, metric_definitions=METRIC_DEFINITIONS),
        ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'recovery_scope.json').write_text(json.dumps(recovery, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'gpu_recovery_scope.json').write_text(json.dumps(gpu_recovery, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'implementation_recovery_scope.json').write_text(json.dumps(implementation, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'exit_reconciliation_scope.json').write_text(json.dumps(exit_reconciliations, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'summary.md').write_text(_markdown(validation, quality_overview, cpu, gpu, missing, selection, recovery,
        gpu_recovery, implementation, exit_reconciliations), encoding='utf-8')
    result = {'passed': True, 'full_scope_complete': not missing, 'measured_stages': sorted(stages),
        'missing_stages': missing, 'new_experiment_started_by_report': False,
        'quality_bootstrap_unit': 'whole request', 'timing_bootstrap_unit': 'request after averaging its3 rounds',
        'bootstrap_replicates': BOOTSTRAP_REPLICATES, 'bootstrap_seed': BOOTSTRAP_SEED,
        'reproduction_command': REPRODUCE_COMMAND,
        'metric_definitions': METRIC_DEFINITIONS,
        'CPU_peak_scope': 'Process-lifetime cumulative, not an independent method peak',
        'GPU_sampling_scope': 'Finite-rate target, not instantaneous hard isolation',
        'inputs': inputs, 'module_source_sha256': _sha(__file__),
        'outputs': {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'complete.json'}}
    (output / 'complete.json').write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    return result
