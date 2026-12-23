"""Read-only Top4 readiness summaries; diagnostic times are not benchmarks."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import statistics

from .common import atomic_json, now, sha_file
from . import prefetch_multihop_report as old

CHECKPOINTS = ('gate_pre_cpu_cutoff', 'native_ids_ready_before_demand')
PRIMARY = CHECKPOINTS[1]
PREDICTION_STATUSES = ('cached_ready', 'transfer_inflight', 'queued_or_missing',
                       'evicted_after_completed', 'unknown', 'nopred')
COPY_STATUSES = ('ready', 'incomplete', 'lost', 'unknown')
SEGMENTS = ('all', 'decode0', 'decode1plus')


def _segment(step, segment):
    return segment == 'all' or (step == 0 if segment == 'decode0' else step >= 1)


def validate_observation(observation):
    """Verify every snapshot and preserve absent/unknown observations."""
    rid, steps = observation['request_id'], observation['steps']
    old.require(type(steps) is int and 0 <= steps <= 64, 'Invalid actual decode count')
    expected = {(name, t, l) for name in CHECKPOINTS for t in range(steps) for l in range(2, 27)}
    checkpoints = observation['checkpoints']
    index = {(r['checkpoint'], r['step'], r['layer']): r for r in checkpoints}
    old.require(len(index) == len(checkpoints) and set(index) == expected,
                'Missing/duplicate physical-layer readiness checkpoint')
    predictions = defaultdict(list)
    copies = defaultdict(list)
    for row in observation['predictions']:
        marker = row['checkpoint'], row['step'], row['layer']
        old.require(row['request_id'] == rid and marker in expected
                    and row['status'] in PREDICTION_STATUSES, 'Invalid predicted-expert observation')
        predictions[marker].append(row)
    old.require(set(predictions) == expected, 'Missing Top4 expert observations')
    seen = set()
    for row in observation['copies']:
        marker = row['checkpoint'], row['step'], row['layer']
        identity = row['checkpoint'], row['physical_copy_id']
        old.require(row['request_id'] == rid and marker in expected
                    and row['status'] in COPY_STATUSES and identity not in seen,
                    'Invalid/duplicate physical-copy observation')
        seen.add(identity)
        copies[marker].append(row)
    for name in CHECKPOINTS:
        old.require(sum(r['checkpoint'] == name for r in observation['copies'])
                    == observation['actual_prefetch_copies'], 'Physical prefetch denominator differs')
    events = []
    for marker, check in sorted(index.items()):
        rows = predictions[marker]
        statuses = Counter(r['status'] for r in rows)
        old.require(check['request_id'] == rid and len(rows) == 4
                    and sorted(r['rank'] for r in rows) == [1, 2, 3, 4]
                    and check['started_ns'] <= check['finished_ns'], 'Invalid four-rank snapshot')
        present = check['prediction_present']
        old.require(type(present) is bool
                    and (statuses['nopred'] == 4 if not present else statuses['nopred'] == 0),
                    'Absent prediction was partly backfilled with future information')
        if present:
            old.require(len({r['expert'] for r in rows}) == 4
                        and all(type(r['expert']) is int and 0 <= r['expert'] < 64 for r in rows),
                        'Predicted Top4 IDs are invalid')
        else:
            old.require(all(r['expert'] is None for r in rows), 'Future prediction leaked into absent snapshot')
        ready = statuses['cached_ready'] == 4
        old.require(check['all_four_ready'] is ready, 'All-four-ready flag disagrees with actual observations')
        if marker[0] == PRIMARY:
            ids = check['actual_ids']
            old.require(len(ids) == len(set(ids)) == 6, 'Primary point is missing native CPU Top6')
        else:
            old.require(check['actual_ids'] is None, 'Gate-pre snapshot already reads native Gate IDs')
        copy_status = Counter(r['status'] for r in copies[marker])
        events.append(dict(request_id=rid, checkpoint=marker[0], step=marker[1], layer=marker[2],
            all_four_ready=ready, prediction_present=present,
            **{status: statuses[status] for status in PREDICTION_STATUSES},
            copy_count=sum(copy_status.values()),
            **{'copy_' + status: copy_status[status] for status in COPY_STATUSES},
            snapshot_us=(check['finished_ns'] - check['started_ns']) / 1000))
    old.require(observation['actual_selection_used_for_classification'] is False
                and observation['synchronization_used'] is False
                and observation['diagnostic_only'] is True,
                'Readiness classification filtered by selection or waited for completion')
    return events


def _summary(rows, *, request_id=None, layer=None):
    count = len(rows)
    ready = sum(r['all_four_ready'] for r in rows)
    counts = {name: sum(r[name] for r in rows) for name in PREDICTION_STATUSES}
    result = dict(events=count, all_four_ready=ready,
        all_four_ready_fraction=ready / count if count else None,
        prediction_absent_events=sum(not r['prediction_present'] for r in rows),
        unknown_events=sum(r['unknown'] > 0 for r in rows),
        ready_experts=counts['cached_ready'], expert_intents=4 * count,
        expert_ready_fraction=counts['cached_ready'] / (4 * count) if count else None,
        **counts,
        **{'copy_' + name: sum(r['copy_' + name] for r in rows) for name in COPY_STATUSES},
        snapshot_us_mean=statistics.mean(r['snapshot_us'] for r in rows) if count else None,
        snapshot_us_p95=old.quantile([r['snapshot_us'] for r in rows], .95),
        snapshot_us_max=max((r['snapshot_us'] for r in rows), default=None))
    if request_id is not None:
        result = dict(request_id=request_id, **result)
    if layer is not None:
        result = dict(layer=layer, **result)
    return result


def aggregate_observations(observations):
    """Whole requests are equal; missing predictions never leave denominators."""
    old.require(observations and len({o['request_id'] for o in observations}) == len(observations),
                'No diagnostic requests or repeated request ID')
    events = [row for observation in observations for row in validate_observation(observation)]
    request_ids = [o['request_id'] for o in observations]
    by_request, by_layer, summary = [], [], []
    for checkpoint in CHECKPOINTS:
        for segment in SEGMENTS:
            subset = [r for r in events if r['checkpoint'] == checkpoint and _segment(r['step'], segment)]
            request_rows = []
            for rid in request_ids:
                own = [r for r in subset if r['request_id'] == rid]
                row = dict(checkpoint=checkpoint, segment=segment, **_summary(own, request_id=rid))
                by_request.append(row)
                if row['events']:
                    request_rows.append(row)
            whole = _summary(subset)
            whole.update(requests=len(request_rows),
                request_equal_all_four_ready_fraction=statistics.mean(r['all_four_ready_fraction'] for r in request_rows)
                    if request_rows else None,
                request_equal_expert_ready_fraction=statistics.mean(r['expert_ready_fraction'] for r in request_rows)
                    if request_rows else None,
                request_equal_prediction_absent_fraction=statistics.mean(r['prediction_absent_events'] / r['events']
                    for r in request_rows) if request_rows else None,
                request_equal_unknown_event_fraction=statistics.mean(r['unknown_events'] / r['events']
                    for r in request_rows) if request_rows else None)
            summary.append(dict(checkpoint=checkpoint, segment=segment, **whole))
            for layer in range(2, 27):
                own = [r for r in subset if r['layer'] == layer]
                fractions = [_summary([r for r in own if r['request_id'] == rid]) for rid in request_ids]
                present = [r for r in fractions if r['events']]
                row = _summary(own, layer=layer)
                row['request_equal_all_four_ready_fraction'] = statistics.mean(
                    r['all_four_ready_fraction'] for r in present) if present else None
                row['requests'] = len(present)
                by_layer.append(dict(checkpoint=checkpoint, segment=segment, **row))
    ranks = []
    copy_reasons = []
    for checkpoint in CHECKPOINTS:
        for rank in range(1, 5):
            part = [p for o in observations for p in o['predictions']
                    if p['checkpoint'] == checkpoint and p['rank'] == rank]
            counts = Counter(r['status'] for r in part)
            ranks.append(dict(checkpoint=checkpoint, rank=rank, intents=len(part),
                **{name: counts[name] for name in PREDICTION_STATUSES}))
        reasons = Counter((r['status'], r['reason']) for o in observations for r in o['copies']
                          if r['checkpoint'] == checkpoint)
        for (status, reason), count in sorted(reasons.items()):
            copy_reasons.append(dict(checkpoint=checkpoint, status=status, reason=reason, physical_copies=count))
    return dict(summary=summary, by_request=by_request, by_layer=by_layer,
                by_rank=ranks, copy_reasons=copy_reasons, events=events)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    old.require(bool(rows), 'No output rows: ' + str(path))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def readiness_for_case(raw, kind):
    observation = raw.get('top4_readiness')
    if kind == 'warmup':
        old.require(observation is None, 'Warmup unexpectedly retained diagnostic probes')
        return None
    old.require(kind in ('smoke', 'diagnose') and isinstance(observation, dict),
                'Missing smoke/diagnostic readiness observations')
    old.require(observation['request_id'] == raw['id']
                and observation['steps'] == raw['decode_steps'],
                'Readiness snapshot belongs to another request')
    validate_observation(observation)
    actual = [row for row in raw['transfers'] if row['kind'] == 'prefetch']
    old.require(len(actual) == observation['actual_prefetch_copies'], 'Actual prefetch count differs from probe')
    for copied in observation['copies']:
        index = copied['physical_copy_id']
        old.require(type(index) is int and 0 <= index < len(raw['transfers']),
                    'Physical-copy ID is outside its actual transport records')
        original = raw['transfers'][index]
        old.require(original['kind'] == 'prefetch' and original['phase'] == 'decode'
                    and all(original[field] == copied[field] for field in ('step', 'layer', 'expert', 'submit_ns')),
                    'Readiness copy differs from actual transport identity')
    return observation


def report():
    from .top4_readiness import ROOT, EX, PARENT, CONFIRMATION, budget, prediction_reference
    from .speculating_experts import usable
    from .prefetch_residual_report import validate_request
    inputs = {}
    cfg = old._configuration(ROOT, inputs)
    for phase in ('audit', 'diagnose'):
        receipt = old._read(ROOT / 'receipts' / (phase + '.json'), inputs)
        path = ROOT / 'phases' / (phase + '.json')
        stage = old._read(path, inputs)
        old.require(receipt['passed'] and stage['passed']
                    and receipt['identity'] == stage['identity'] == cfg['identity']
                    and receipt['output_sha256'] == sha_file(path)
                    and usable(Path(receipt['attempt']), phase == 'diagnose'),
                    'Diagnostic stage or resource-release receipt differs')
    fresh = old._read(CONFIRMATION, inputs)
    old.require(sha_file(CONFIRMATION) == cfg['confirmation_sha256'], 'Frozen request selection changed')
    items = fresh['requests']
    ids = [r['id'] for r in items]
    old.require(len(ids) == 5 and ids == cfg['confirmation_request_ids'], 'Fixed five requests differ')
    truths = {item['id']: old._truth(item, inputs) for item in items}
    refs = {rid: prediction_reference('native', rid) for rid in ids}
    cases = [('smoke', ROOT / 'smoke' / 'requests', ids[:2], 8, True),
             ('warmup', ROOT / 'diagnose' / 'warmup', ids[:1], 8, False),
             ('diagnose', ROOT / 'diagnose' / 'requests', ids, 64, False)]
    observations, checks, files = [], 0, []
    for kind, directory, expected_ids, steps, audit in cases:
        paths = sorted(directory.glob('*.json.gz'))
        old.require(len(paths) == len(expected_ids), 'Incomplete ' + kind + ' request files')
        seen = set()
        for path in paths:
            raw = old._zipped(path, inputs)
            rid = raw['id']
            old.require(rid in expected_ids and rid not in seen
                        and raw['diagnostic_kind'] == kind
                        and raw['diagnostic_identity'] == cfg['identity']
                        and raw['performance_comparison'] is False,
                        'Diagnostic case identity differs')
            seen.add(rid)
            checks += validate_request(raw, steps=steps, arm='native', reference=refs[rid],
                                       truth=truths[rid], audit=audit)
            observation = readiness_for_case(raw, kind)
            if audit:
                old.require(raw['native_residual_audit_calls'] == 25 * steps,
                            'Smoke did not execute the actual native residual helper')
            if kind == 'diagnose':
                observations.append(observation)
            files.append(dict(path=str(path), kind=kind, id=rid, steps=steps, sha256=sha_file(path)))
        old.require(seen == set(expected_ids), 'Missing request in ' + kind)
    old.require(checks == 8600, 'Actual old-CPU reference coverage differs')
    result = aggregate_observations(observations)
    for row in result['summary']:
        expected = {'all': 8000, 'decode0': 125, 'decode1plus': 7875}[row['segment']]
        old.require(row['events'] == expected, 'Primary/secondary diagnostic denominator differs')
    budget(256 << 10)
    destination = ROOT / 'report'
    for name in ('summary', 'by_request', 'by_layer', 'by_rank', 'copy_reasons'):
        _write(destination / (name + '.csv'), result[name])
    memory = old._read(ROOT / 'diagnose' / 'memory.json', inputs)
    old.require(memory['sampled_peak'] < 13_000_000_000, 'Diagnostic exceeded the sampled GPU target')
    # Keep the already sealed same-round timings separate from the probes.
    perf_path = PARENT / 'report' / 'summary.csv'
    inputs[str(perf_path)] = sha_file(perf_path)
    with perf_path.open(newline='') as stream:
        performance = list(csv.DictReader(stream))
    historical = {r['method']: dict(request_ms=float(r['request_ms']),
        decode_ms_per_token=float(r['decode_ms_per_token'])) for r in performance}
    old.require({'native', 'demand'} <= set(historical), 'Parent same-round timings are unavailable')
    main = next(r for r in result['summary'] if r['checkpoint'] == PRIMARY and r['segment'] == 'all')
    pre = next(r for r in result['summary'] if r['checkpoint'] == CHECKPOINTS[0] and r['segment'] == 'all')
    payload = dict(passed=True, identity=cfg['identity'], at=now(), primary_checkpoint=PRIMARY,
        requests=5, rounds=1, decode_steps=320, target_layer_events_per_checkpoint=8000,
        diagnostic_only=True, formal_performance_rerun=False, observations=result['summary'],
        all_physical_copy_status_without_selection_filter=True,
        unknown_separately_counted=True,
        unknown_handling='Unknown and absent predictions remain in all-event denominator; separately counted, never recoded as known incomplete',
        historical_same_round_performance=historical, actual_reference_checks=checks,
        smoke_requests=2, warmup_requests=1, actual_gpu_sampled_peak_bytes=memory['sampled_peak'],
        files=files, inputs=inputs)
    atomic_json(destination / 'summary.json', payload)
    lines = ['DeepSeek 固定一层 Top4：独立就绪诊断', '',
        '配置沿用已封存的最终版本：CPU联合检索、gamma-only、310专家槽、首MoE层常驻、单H2D流和最多两笔预取在途。',
        '固定同5道GSM8K，每题一次、64次真实decode，目标物理层2–26：每个检查点共8000个Token×层事件。两次8步smoke和一次8步预热不进入下列比例。',
        '', '主检查点：真实原生Top-6 ID已可供CPU调度、原生批次保护建立后、首次按需获取之前。',
        f"Top4全部就绪：{main['all_four_ready']}/{main['events']} = {main['request_equal_all_four_ready_fraction']:.4%}（请求等权）。",
        f"4个预测专家逐个计的就绪比例：{main['ready_experts']}/{main['expert_intents']} = {main['request_equal_expert_ready_fraction']:.4%}。",
        f"尚无预测的目标事件{main['prediction_absent_events']}；包含未知状态的目标事件{main['unknown_events']}，均保留在8000个事件的分母中。", '',
        f"更早的Gate-pre CPU钩子：全部就绪{pre['all_four_ready']}/{pre['events']} = {pre['request_equal_all_four_ready_fraction']:.4%}。",
        '这个更早边界是CPU提交原生Gate之前的钩子，不是GPU Gate完成时刻。每次顺序Event.query快照都保存开始/结束区间；不等待复制完成，不把观察时刻伪装成单一GPU时间戳。', '',
        f"主检查点快照CPU区间：mean {main['snapshot_us_mean']:.3f} μs，P95 {main['snapshot_us_p95']:.3f} μs，max {main['snapshot_us_max']:.3f} μs；这是探针自身区间，不是原生层延迟。", '',
        '就绪包含本来已经驻留的专家：不要求再搬一次。复制已完成且同一有效槽/世代仍映射该专家也算就绪。四个预测ID全部检查，不依据其是否进入真实Top-6过滤。',
        'transfer_inflight表示当前副本复制未完成；queued_or_missing表示尚无有效可用副本；evicted_after_completed表示曾完成的相关副本已失去驻留；unknown单列。',
        'copy_reasons.csv按真实启动的物理预取复制独立对账，复用同一在途复制不重复计数；某专家后来重新加载可能就绪，但原物理副本仍可能记为失去驻留，两种口径分别报告。', '',
        '物理层 | 全部Top4就绪事件/全部事件 | 请求等权比例']
    for row in result['by_layer']:
        if row['checkpoint'] == PRIMARY and row['segment'] == 'all':
            lines.append(f"{row['layer']} | {row['all_four_ready']}/{row['events']} | {row['request_equal_all_four_ready_fraction']:.4%}")
    lines += ['', '本轮只补诊断，不重测正式性能。探针及其锁、CPU包装会扰动时序，本轮请求耗时不能替换封存的正式计时。',
        f"旧同轮封存计时：按需LRU完整请求{historical['demand']['request_ms']:.3f}ms、decode {historical['demand']['decode_ms_per_token']:.6f}ms/Token；最终方法完整请求{historical['native']['request_ms']:.3f}ms、decode {historical['native']['decode_ms_per_token']:.6f}ms/Token。", 
        '本诊断不把就绪率等同于预测准确率，也不根据它重新推导端到端加速。', '',
        f'全部8个请求共{checks}次旧CPU逐事件预测参考核对；smoke进一步核对BF16状态、真实分支、残差；全部请求核对原生路由和生成Token，完整请求另核对自然停止原因。',
        '明细：by_request.csv、by_layer.csv、by_rank.csv、copy_reasons.csv；完整逐事件状态保存在原始压缩请求日志。']
    (destination / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
    (ROOT / 'REPRODUCE.txt').write_text('cd /opt/moe/project\npython3 -m moe_am.top4_readiness run\npython3 -m moe_am.top4_readiness status\n')
    outputs = {str(path): sha_file(path) for path in destination.iterdir() if path.is_file()}
    outputs[str(ROOT / 'REPRODUCE.txt')] = sha_file(ROOT / 'REPRODUCE.txt')
    proof = dict(passed=True, identity=cfg['identity'], actual_reference_checks=checks,
        requests=5, events_per_checkpoint=8000, summary=result['summary'], inputs=inputs, outputs=outputs,
        native_generation_routes_unchanged=True, original_performance_unchanged=True, resources=budget())
    atomic_json(ROOT / 'verification.json', proof)
    return dict(passed=True, verification_sha256=sha_file(ROOT / 'verification.json'),
                actual_reference_checks=checks, primary=main, secondary=pre)
