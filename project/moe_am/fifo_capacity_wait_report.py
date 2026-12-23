"""Independent final report: preserve the sealed45-trial report and clarify wait scopes.

No scientific work happens on import.  The formal performance figures are
reused byte-for-byte by reference; a new15-trial diagnostic is a separate panel.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

ROOT = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
ARMS = ('demand', 'coarse', 'fifo')
FROZEN_REPORT_SOURCE = Path('/opt/moe/project/moe_am/fifo_capacity_report.py')
DEFINITIONS = {
    'observed_CPU_sync_subpath_ms': '已观测CPU同步子路径，非完整主链路搬运等待；包括query/record小开销，不是严格纯DMA数学下界。',
    'GPU_model_event_dependency_wait_ms_formal45': '正式45轮未测；模型流consumer.wait_event的GPU依赖等待不包含在上述CPU同步子路径中。',
    'all_request_demand_gpu_wait_events': 'cache_stats.demand_gpu_wait_events：全请求prefill+decode的GPU依赖事件次数，不是持续时间。',
    'inclusive_acquire_ms': '含锁、查槽、调度、提交、驱逐等协调的acquire墙钟，不等同纯搬运等待。',
    'decode_h2d_stream_span_ms': '复制流CUDA event区间，可能含提交间隙，不等同纯DMA时间。',
    'nonadditive': 'CPU同步、inclusive acquire与复制流区间不能相加或相减推导完整模型等待。',
    'diagnostic_scope': '新增15个诊断请求=同5题×3arm×1轮；不是45轮重测，不能填回45轮未测字段。',
    'decode_gpu_wait_envelope_ms': '模型流中实际wait_event前A到后B的包络，含事件/流命令开销；不是精确semaphore stall或纯DMA。',
    'decode_remaining_copy_at_before_marker_ms': '同锚点跨流时间max(0,copy_end−A)；A时刻尚未完成的复制时间，非精确semaphore stall。',
    'actual_semaphore_stall_ms': '本轮仍未测精确硬件semaphore stall；留空，不能用包络或CPU同步替代。',
}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _write(path, rows):
    rows = list(rows); path = Path(path)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _number(value):
    if value is None or value == '':
        return None
    value = float(value); _need(math.isfinite(value), 'Nonfinite completed metric')
    return value


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _input(path, inputs, expected=None):
    actual = _sha(path)
    _need(expected is None or expected == actual, 'Sealed source changed: ' + str(path))
    inputs[str(path)] = actual
    return actual


def _formal_sources(root, inputs):
    primary = root / 'complete.json'; old = root / 'report'; proof = _read(old / 'complete.json')
    _need(_read(primary).get('passed') and proof.get('passed') and proof.get('full_scope_complete'),
          'The primary scientific report must already be complete')
    _input(primary, inputs); _input(old / 'complete.json', inputs)
    _input(FROZEN_REPORT_SOURCE, inputs, proof['module_source_sha256'])
    for name, expected in proof['outputs'].items():
        _input(old / name, inputs, expected)
    return proof


def control_provenance(root, old_proof, inputs):
    """Keep the old as-recorded control identity; never rewrite its old seal."""
    execution = root.parent.parent / 'execution' / root.name
    audit_path = execution / 'primary_postseal_input_check.json'
    mapping = None
    if audit_path.exists():
        audit = _read(audit_path)
        _need(audit.get('passed') and audit.get('old_report_not_modified') is True,
              'Post-seal input audit did not preserve the primary report')
        update = audit['mutable_control_update']; mutable = Path(update['path'])
        recorded = Path(audit['as_recorded_exact_copy'])
        _need(mutable.resolve() == (execution/'gpu_launch_recovery/control_observations.json').resolve()
              and recorded.resolve() == (execution/'gpu_exit_reconciliation/smoke/control_observations.json').resolve(),
              'Mutable-control mapping is outside the documented control paths')
        _need(old_proof['inputs'].get(str(mutable)) == update['expected'], 'Recorded control SHA differs from primary seal')
        _input(audit_path, inputs); _input(mutable, inputs, update['actual'])
        _input(recorded, inputs, update['expected'])
        mapping = {'mutable_path': str(mutable), 'as_recorded_expected_sha256': update['expected'],
            'current_actual_sha256': update['actual'], 'as_recorded_immutable_copy': str(recorded),
            'immutable_copy_sha256': update['expected'], 'audit_path': str(audit_path), 'audit_sha256': _sha(audit_path),
            'classification': 'Legitimate outer host-scope final publication, not changed scientific data',
            'old_report_not_modified': True}
    checked = 0
    for path, expected in old_proof['inputs'].items():
        if mapping and path == mapping['mutable_path']:
            continue
        _input(Path(path), inputs, expected); checked += 1
    return {'passed': True, 'unchanged_scientific_input_files_verified': checked,
            'mutable_control_mapping': mapping, 'original_report_inputs_rewritten': False}


def capacity_rows(root, inputs):
    proof_path = root/'test/complete.json'; proof = _read(proof_path)
    _need(proof.get('passed') is True, 'Held-out capacity test is not complete')
    _input(proof_path, inputs)
    quality_path = root/'test/quality.csv'
    _input(quality_path, inputs, proof['outputs']['quality.csv'])
    selected = [r for r in _rows(quality_path) if r['scope'] == 'main' and r['category'] == 'all']
    quality = {(int(r['capacity']), int(r['seed'])): r for r in selected}
    _need(len(quality) == len(selected) == 8, 'Need four capacities in both held-out orders')
    cpu = {int(r['capacity']): r for r in _rows(root/'report/cpu_summary.csv')}
    choice_path = root/'selection.json'; choice = _read(choice_path)
    _need(choice.get('passed') and choice.get('test_labels_used_for_choice') is False,
          'Capacity choice must remain validation-only')
    _input(choice_path, inputs)
    result = []
    for count in (0, 64, 256, 1024):
        a, b = quality[count, 17], quality[count, 23]
        _need(int(a['requests']) == int(b['requests']) == 200, 'Quality table is not the same200 test requests')
        timing = cpu[count]
        result.append({'capacity': count, 'test_requests_per_order': 200,
            'recall_seed17': _number(a['recall_at6']), 'recall_seed23': _number(b['recall_at6']),
            'exact_seed17': _number(a['exact_set']), 'exact_seed23': _number(b['exact_set']),
            'CPU_replay_token_ms': _number(timing['token_wall_us'])/1000,
            'CPU_ready_prediction_us': _number(timing['cpu_ready_us']),
            'CPU_replay_maintenance_us': _number(timing['maintenance_us']),
            'fine_payload_bytes': _number(timing['fine_preallocated_payload_bytes']),
            'fine_payload_MB': _number(timing['fine_preallocated_payload_bytes'])/1e6,
            'CPU_RSS_after_MB': _number(timing['after_rss_bytes'])/1e6,
            'CPU_PSS_after_MB': _number(timing['after_pss_bytes'])/1e6,
            'CPU_timing_requests': 5, 'CPU_rounds': 3,
            'selected_for_GPU_from_validation': count == choice['chosen_capacity'],
            'memory_scope': 'CPU replay worker after-request RSS/PSS, not GPU inference process; MB=1000000bytes'})
    return result, choice


def formal_dependency_counts(root, old_proof, inputs):
    by_arm = defaultdict(lambda: defaultdict(list)); paths = []
    for path in sorted((root / 'gpu/request').glob('round*/*/*/trial.json')):
        expected = old_proof['inputs'].get(str(path))
        _need(expected is not None, 'A raw trial is outside the sealed formal report')
        _input(path, inputs, expected); trial = _read(path)
        count = trial.get('cache_stats', {}).get('demand_gpu_wait_events')
        _need(count is None or type(count) is int and count >= 0, 'Invalid GPU dependency event count')
        by_arm[trial['arm']][trial['request_id']].append((int(trial['round']), count))
        paths.append(str(path))
    _need(len(paths) == 45 and set(by_arm) == set(ARMS), 'Formal request panel is not45 trials')
    result = {}
    for arm, requests in by_arm.items():
        _need(len(requests) == 5 and all(sorted(r[0] for r in repeats) == [0, 1, 2] for repeats in requests.values()),
              'Formal count panel is not5 paired requests×3 rounds')
        result[arm] = {'mean_all_request_demand_gpu_wait_events': _mean(
            _mean(count for _, count in repeats) for repeats in requests.values()),
            'requests': 5, 'rounds': 3, 'trials': 15,
            'scope': 'prefill+decode; dependency count only, not elapsed wait'}
    return result


def performance_rows(summary, dependency_counts):
    result = []
    for raw in summary:
        arm = raw['arm']; _need(arm in ARMS, 'Unexpected formal inference arm')
        row = {'arm': arm, 'unique_requests': 5, 'rounds': 3, 'formal_trials': 15,
            'request_ms': _number(raw['request_ms']), 'decode_ms_per_token': _number(raw['decode_ms_per_token']),
            'decode_tokens_per_second': _number(raw['decode_tokens_per_second']),
            'observed_CPU_sync_subpath_ms': _number(raw['model_decode_transfer_synchronize_wall_ms']),
            'inclusive_acquire_ms': _number(raw['critical_acquire_wall_ms']),
            'decode_h2d_stream_span_ms': _number(raw['decode_h2d_gpu_stream_ms']),
            'all_request_demand_gpu_wait_events': dependency_counts[arm]['mean_all_request_demand_gpu_wait_events'],
            'GPU_model_event_dependency_wait_ms_formal45': None,
            'GPU_model_wait_reason': 'Not measured in formal45; separate15-trial diagnostic must not replace this field',
            'tail_drain_ms': _number(raw['tail_drain_ms']), 'prefill_ms': _number(raw['prefill_ms']),
            'prefix_restore_s_outside_request': _number(raw.get('prefix_restore_s')),
            'source': 'sealed report/gpu_summary.csv; no formal trial rerun'}
        for name in ('decode_physical_demand_transfers', 'decode_physical_prefetch_transfers',
                     'decode_physical_transfers', 'useful_prefetch_ready_accesses', 'prefetch_inflight_used_accesses'):
            row[name + '_mean_per_request'] = _number(raw.get(name))
            value = row[name + '_mean_per_request']
            row[name + '_total15_trials'] = int(round(value*15)) if value is not None else None
        result.append(row)
    _need({r['arm'] for r in result} == set(ARMS), 'Missing formal performance arm')
    return result


def diagnostic_rows(probe, old_request_rows, inputs, *, formal_root=None):
    path = probe / 'complete.json'; receipt = _read(path)
    _need(receipt.get('passed') is True and isinstance(receipt['trials'], list) and len(receipt['trials']) == 15,
          'Independent diagnostic requires15 completed trials')
    _input(path, inputs)
    formal_root = Path(formal_root) if formal_root is not None else probe.parent
    _input(formal_root / 'gpu/request/complete.json', inputs, receipt['formal45_sha256'])
    _input(formal_root / 'selection.json', inputs, receipt['selection_sha256'])
    for relative, expected in receipt['outputs'].items():
        source = (probe / relative).resolve()
        _need(source.is_relative_to(probe.resolve()), 'Diagnostic artifact escapes its own directory')
        _input(source, inputs, expected)
    calibration = probe / receipt['calibration']; summary_path = probe / receipt['summary']
    _need(_read(calibration).get('passed') is True, 'Diagnostic anchor calibration did not pass')
    _need(str(calibration.resolve()) in inputs and str(summary_path.resolve()) in inputs,
          'Calibration and summary are not bound by the completed diagnostic')
    rows = _rows(summary_path)
    _need(len(rows) == 15, 'Diagnostic summary must contain15 independent requests')
    formal = {(r['arm'], r['request_id']): int(float(r['decode_steps'])) for r in old_request_rows}
    seen = set(); detail = []; by_arm = defaultdict(list)
    fields = ('decode_wait_events', 'decode_no_wait_calls', 'prefill_wait_events',
        'decode_gpu_wait_envelope_ms', 'decode_remaining_copy_at_before_marker_ms',
        'decode_gpu_wait_envelope_ms_per_token', 'decode_remaining_copy_at_before_marker_ms_per_token',
        'decode_host_probe_submit_us', 'diag_decode_ms', 'diag_request_ms')
    for raw in rows:
        key = raw['arm'], raw['request_id']
        _need(key not in seen and key in formal and int(raw['decode_steps']) == formal[key],
              'Diagnostic IDs/actual decode lengths differ from the formal fixed5')
        seen.add(key)
        value = {k: _number(raw[k]) for k in fields}
        _need(all(v is not None and v >= 0 for v in value.values()), 'Invalid measured diagnostic field')
        _need(_number(raw['actual_semaphore_stall_ms']) is None and raw['actual_semaphore_stall_reason'],
              'This probe does not measure exact hardware semaphore stall')
        steps = int(raw['decode_steps'])
        value.update(request_id=raw['request_id'], arm=raw['arm'], decode_steps=steps,
            diag_decode_ms_per_token=value['diag_decode_ms'] / steps if steps else None,
            actual_semaphore_stall_ms=None, actual_semaphore_stall_reason=raw['actual_semaphore_stall_reason'])
        detail.append(value); by_arm[raw['arm']].append(value)
    _need(seen == set(formal) and set(by_arm) == set(ARMS) and all(len(v) == 5 for v in by_arm.values()),
          'Diagnostic is not the same5 requests for all3 arms')
    summary = []
    for arm in ARMS:
        selected = by_arm[arm]
        summary.append({'arm': arm, 'requests': 5, 'rounds': 1, 'trials': 5,
            **{k: _mean(r[k] for r in selected) for k in (*fields, 'diag_decode_ms_per_token')},
            'actual_semaphore_stall_ms': None,
            'actual_semaphore_stall_reason': 'Event envelope/remaining-copy diagnostic is not exact semaphore stall',
            'population': 'same5_requests_as_formal; independent15_diagnostic_trials_not45_remeasurement',
            'weighting': 'requests_equal'})
    return summary, detail, {'path': str(path), 'sha256': _sha(path), 'trials': 15,
        'calibration_path': str(calibration), 'calibration_sha256': _sha(calibration),
        'summary_path': str(summary_path), 'summary_sha256': _sha(summary_path)}


def _fmt(value):
    return '未测' if value is None else f'{value:.3f}'


def resource_scope(root, inputs, gpu_summary):
    receipt_path = root/'receipts/request.json'
    result = {'cgroup_memory_current_peak_events_saved': False,
        'RAM_scope_warning': 'RSS/PSS are not cgroup charged usage. No memory.current/peak/events were saved; discrepancy is unresolved. Do not infer cgroup failure or claim process peak<=64GiB.',
        'GPU_sampling_separate_from_host_RAM': True,
        'GPU_sample_target_bytes': 13_000_000_000,
        'GPU_sampled_peak_bytes': max((_number(r.get('sampled_device_peak_since_worker_start_bytes_maximum'))
                                      or _number(r.get('sampled_device_peak_since_worker_start_bytes')) or 0)
                                     for r in gpu_summary)}
    if receipt_path.exists():
        receipt = _read(receipt_path); _input(receipt_path, inputs)
        attempt = Path(receipt['attempt'])
        for name in ('applied_limits.json', 'kernel_limits.json'):
            path = attempt/name
            if path.exists():
                _input(path, inputs); result[name] = _read(path)
    candidates = []
    for path in (root/'gpu/request').glob('round*/*/*/trial.json'):
        raw = _read(path); memory = raw.get('cpu_memory', {})
        if memory.get('VmHWM_bytes') is not None:
            candidates.append((memory['VmHWM_bytes'], str(path), memory))
    if candidates:
        _, path, memory = max(candidates)
        _input(Path(path), inputs)
        result.update(representative_trial_path=path, actual_proc_cpu_memory=memory)
    return result


def _markdown(performance, diagnostic, missing_probe, capacities, choice, provenance, resources, comparison):
    text = ['正式结果与新增等待诊断分开报告，原45轮和原封存报告保持不变。', '',
        '四容量的独立测试质量与CPU成本（质量每顺序200题；CPU固定5题各3轮）：', '',
        '| FIFO容量 | Recall@6 顺序17 / 23 | 完整命中率 顺序17 / 23 | CPU回放 ms/Token | 细库MB | CPU RSS/PSS MB |',
        '|---:|---:|---:|---:|---:|---:|']
    for row in capacities:
        text.append(f"| {row['capacity']} | {row['recall_seed17']*100:.4f}% / {row['recall_seed23']*100:.4f}% | "
            f"{row['exact_seed17']*100:.4f}% / {row['exact_seed23']*100:.4f}% | {_fmt(row['CPU_replay_token_ms'])} | "
            f"{_fmt(row['fine_payload_MB'])} | {_fmt(row['CPU_RSS_after_MB'])} / {_fmt(row['CPU_PSS_after_MB'])} |")
    chosen = next(r for r in capacities if r['capacity'] == choice['chosen_capacity'])
    full = next(r for r in capacities if r['capacity'] == 1024)
    text += ['', f"64条细库只需{chosen['fine_payload_MB']:.3f} MB，为1024条的{chosen['fine_payload_bytes']/full['fine_payload_bytes']:.4f}倍；"
        '验证集上保留的预测增益及选择依据如下，未用测试结果重新选容量。']
    text += ['', f"GPU使用的容量{choice['chosen_capacity']}只依据80题验证集提前冻结，未用200题测试结果选择。依据：{choice['reason']}", '',
        '两个顺序是同一200题，不能合称400个独立样本。CPU时间包含每Token历史维护，RSS/PSS来自CPU回放worker；'
        '表内MB=1,000,000字节，不是GPU推理进程内存。', '',
        '| 方法 | 完整请求 ms | decode ms/Token | decode Token/s | 已观测CPU同步子路径 ms | GPU依赖事件次数（全请求） |',
        '|---|---:|---:|---:|---:|---:|']
    for row in performance:
        text.append('| ' + row['arm'] + ' | ' + ' | '.join(_fmt(row[k]) for k in
            ('request_ms', 'decode_ms_per_token', 'decode_tokens_per_second', 'observed_CPU_sync_subpath_ms',
             'all_request_demand_gpu_wait_events')) + ' |')
    fastest = min(performance, key=lambda r: r['request_ms'])
    fifo = next(r for r in performance if r['arm'] == 'fifo')
    text += ['', f"正式完整请求以{fastest['arm']}（按需LRU）{fastest['request_ms']/1000:.3f}秒最快；"
        f"FIFO为{fifo['request_ms']/1000:.3f}秒。"]
    if comparison:
        low, high = _number(comparison['ci95_low']), _number(comparison['ci95_high'])
        text += [f"FIFO−coarse的配对差为{float(comparison['delta']):.2f} ms，95%区间[{low:.2f}, {high:.2f}] ms；"
            + ('区间跨0，不能据此认定FIFO更快。' if low <= 0 <= high else '仅代表本机固定5题条件下的配对证据。')]
    text += ['', '正式45轮decode搬运与预取使用（每题3轮先平均，再5题等权；合计覆盖每组15次请求）：', '',
        '| 方法 | 按需copy/请求 | 预取copy/请求 | 合计copy/请求 | 15次合计copy | 获取时已ready的预取访问/请求 | 含协调acquire ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in performance:
        text.append('| ' + row['arm'] + ' | ' + ' | '.join(_fmt(row.get(k)) for k in
            ('decode_physical_demand_transfers_mean_per_request', 'decode_physical_prefetch_transfers_mean_per_request',
             'decode_physical_transfers_mean_per_request', 'decode_physical_transfers_total15_trials',
             'useful_prefetch_ready_accesses_mean_per_request', 'inclusive_acquire_ms')) + ' |')
    text += ['', '这张表引用正式5题×3轮×3组的45次请求。质量、CPU回放、配对区间、搬运与内存原数值在随附原表中。'
        '每组先题内平均3轮，再5题等权；三组不是15个不同题目。', '',
        '口径纠正：model_decode_transfer_synchronize_wall_ms只覆盖已观测CPU同步子路径，'
        '不覆盖模型流consumer.wait_event的GPU事件依赖等待，还含query/record开销；'
        '不能称完整主链路搬运等待或严格纯DMA下界。正式45轮的GPU依赖等待时长仍标为未测。'
        'demand_gpu_wait_events是prefill+decode全请求依赖次数，不能当作毫秒。'
        'inclusive acquire含协调，CUDA复制流区间可能含提交间隙，三者不能相加或相减推导完整等待。', '',
        '新增GPU依赖等待诊断：同5题×3组×1轮，共15次独立诊断请求；它不是正式45轮重测。']
    if missing_probe:
        text += ['', '等待诊断尚未完成：' + missing_probe + '。不填旧数字。']
    elif diagnostic:
        text += ['', '| 方法 | 诊断题数 | wait_event包络 ms | A时刻剩余复制 ms | 诊断decode ms/Token |', '|---|---:|---:|---:|---:|']
        for row in diagnostic:
            text.append(f"| {row['arm']} | {row['requests']} | {_fmt(row.get('decode_gpu_wait_envelope_ms'))} | "
                f"{_fmt(row.get('decode_remaining_copy_at_before_marker_ms'))} | {_fmt(row.get('diag_decode_ms_per_token'))} |")
        text += ['', 'A/B位于同模型流实际wait_event前后，A→B是包络，包含事件及流命令开销；'
            '另按共同锚点计算max(0,copy_end−A)，表示A时刻尚未完成的复制。两者均不叫精确semaphore stall或纯DMA。'
            'actual_semaphore_stall_ms仍未测并留空。诊断增加了打点，请求延迟不能替换正式45轮性能；'
            '原始有符号值、无依赖调用和覆盖范围保留在probe原文件。'
            '每题每臂仅1轮，没有重复稳定性测量；校准显示A/B标记自身增加提交开销、已ready也有非零包络，不能从请求延迟简单扣除。']
    text += ['', '请求计时外的prefix恢复是独立样本初始化，计入整轮墙钟，不能解释为线上每请求必须重建历史。'
        '专家缓存逻辑冷、prefill自然填充；按需组也保留共同粗库/历史/输入资源，不是最低RAM部署基线。'
        '需求获取时已ready且有prefetch_origin的访问包含后续Token复用，不证明native Gate前完成。', '',
        '操作性告警附录：原报告中的metadata序列化恢复、初始化NVML控制超时、Pure hook实现错误及'
        '已通过smoke后的退出监控告警均保留原收据与独立资源复核。失败尝试不混入45轮正式性能。'
        '详见原封存report目录及本报告输入SHA清单。']
    if provenance['mutable_control_mapping']:
        mapping = provenance['mutable_control_mapping']
        text += ['', '控制记录版本说明：原报告引用的host控制记录随后在外层scope退出时合法更新，'
            f"原SHA {mapping['as_recorded_expected_sha256']}的原字节仍保存在不可变副本中；"
            f"当前SHA为{mapping['current_actual_sha256']}。"
            f"另{provenance['unchanged_scientific_input_files_verified']}份科学输入逐份SHA一致。"
            '这不是45轮科学数据变化，也没有覆盖原报告；对应路径及SHA见control_provenance.json。']
    memory = resources.get('actual_proc_cpu_memory', {})
    text += ['', '资源范围告警：Docker配置及已存kernel memory.max为64GiB、CPU配额4核；'
        f"实际/proc快照RSS/PSS约{_fmt(_number(memory.get('VmRSS_bytes'))/1e9 if memory.get('VmRSS_bytes') is not None else None)} / "
        f"{_fmt(_number(memory.get('Pss_bytes'))/1e9 if memory.get('Pss_bytes') is not None else None)} GB。"
        'RSS/PSS不等于cgroup charged用量；未保存memory.current/peak/events，差异未定位。'
        '不能据此判定cgroup失效，也不能声称进程主存峰值≤64GiB。'
        f"GPU有限采样峰值{resources['GPU_sampled_peak_bytes']/1e9:.3f} GB与13GB采样目标的核对独立成立，"
        '不代表主存问题已解释或瞬时硬隔离。资源证据与限制见resource_scope.json。']
    text += ['', '复现入口（已完成阶段按收据复用，不重新运行旧流程）：', '', '```bash',
        'python3 -m moe_am.fifo_capacity_resume run', 'python3 -m moe_am.fifo_capacity_wait_run run',
        'python3 -m moe_am.fifo_capacity_wait_finalize run', '```']
    return '\n'.join(text) + '\n'


def report(root=ROOT, *, probe_root=None):
    root = Path(root).resolve(); output = root / 'final_report'; inputs = {}
    old = _formal_sources(root, inputs)
    provenance = control_provenance(root, old, inputs)
    capacities, choice = capacity_rows(root, inputs)
    counts = formal_dependency_counts(root, old, inputs)
    gpu_summary = _rows(root / 'report/gpu_summary.csv')
    performance = performance_rows(gpu_summary, counts)
    resources = resource_scope(root, inputs, gpu_summary)
    comparisons = [r for r in _rows(root/'report/gpu_paired.csv') if r.get('candidate') == 'fifo'
                   and r.get('reference') == 'coarse' and r.get('metric') == 'request_ms']
    comparison = comparisons[0] if comparisons else None
    diagnostic, diagnostic_detail, probe_receipt = [], [], None
    missing_probe = 'No completed independent wait-probe receipt'
    probe = Path(probe_root).resolve() if probe_root is not None else root / 'wait_probe'
    if (probe / 'complete.json').exists():
        diagnostic, diagnostic_detail, probe_receipt = diagnostic_rows(probe,
            _rows(root / 'report/gpu_by_request.csv'), inputs, formal_root=root)
        release_path = probe / 'release_complete.json'
        if release_path.exists():
            _need(_read(release_path).get('passed') is True, 'Diagnostic outer resource release is not verified')
            _input(release_path, inputs)
            probe_receipt.update(resource_release_verified=True, release_complete_path=str(release_path),
                                 release_complete_sha256=_sha(release_path))
            missing_probe = None
        else:
            probe_receipt['resource_release_verified'] = False
            missing_probe = 'Diagnostic science completed; outer resource-release receipt not yet available'
    output.mkdir(parents=True, exist_ok=True)
    _write(output / 'performance_main.csv', performance)
    _write(output / 'capacity_main.csv', capacities)
    _write(output / 'formal_dependency_counts.csv', [dict(value, arm=arm) for arm, value in sorted(counts.items())])
    _write(output / 'diagnostic_wait_summary.csv', diagnostic)
    _write(output / 'diagnostic_wait_by_request.csv', diagnostic_detail)
    copied = {}
    for name in ('cpu_summary.csv', 'cpu_paired.csv', 'quality_paired.csv', 'gpu_paired.csv', 'setup_and_scope.json'):
        target = output / ('formal_' + name)
        shutil.copyfile(root / 'report' / name, target)
        _need(_sha(target) == old['outputs'][name], 'Referenced formal table copy changed')
        copied[target.name] = old['outputs'][name]
    (output / 'metric_definitions.json').write_text(json.dumps(DEFINITIONS, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'control_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'selection.json').write_text(json.dumps(choice, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'resource_scope.json').write_text(json.dumps(resources, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    (output / 'summary.md').write_text(_markdown(performance, diagnostic, missing_probe, capacities, choice, provenance, resources, comparison), encoding='utf-8')
    # Recheck the original seal after writing only in the independent new tree.
    for name, expected in old['outputs'].items():
        _need(_sha(root / 'report' / name) == expected, 'An original report artifact changed')
    result = {'passed': True, 'full_scope_complete': bool(probe_receipt and probe_receipt.get('resource_release_verified')),
        'primary_complete_sha256': inputs[str(root / 'complete.json')],
        'original_report_complete_sha256': inputs[str(root / 'report/complete.json')],
        'original_report_source_unchanged': True, 'formal_trials_repeated': False,
        'formal_trials': 45, 'diagnostic_trials': 0 if probe_receipt is None else 15,
        'probe': probe_receipt, 'missing_probe_reason': missing_probe,
        'inputs': inputs, 'copied_formal_files': copied, 'module_source_sha256': _sha(__file__),
        'outputs': {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'complete.json'}}
    (output / 'complete.json').write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    return result
