"""Complete same-round CPU Top-k/lookahead report; no model or GPU work.

The native model always selects six experts. Prefetch budgets five and six
are evaluated with distinct recall and precision denominators. Historical
50-request CPU quality proofs are separate from the fixed-five timing panel.
"""
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_cache_report as cache
from . import cpu_overlap_report as helpers
from . import cpu_incremental_timing_report as counts
from .cpu_incremental_24g_capacity import LIMIT, SLOTS, EXPERT_BYTES

ROOT = Path('/opt/moe/data/results/deepseek_cpu_klook_24g_v1')
ARMS = ('demand', 'l1k6', 'l1k5', 'l2k6', 'l2k5')
MODES = {arm: 'demand' if arm == 'demand' else 'background' for arm in ARMS}
LABELS = {'demand': 'LRU按需', 'l1k6': '提前1层／预取Top6',
          'l1k5': '提前1层／预取Top5', 'l2k6': '提前2层／预取Top6',
          'l2k5': '提前2层／预取Top5'}
COMPARISONS = tuple((arm, 'demand') for arm in ARMS[1:]) + (
    ('l1k5', 'l1k6'), ('l2k6', 'l1k6'), ('l2k5', 'l2k6'), ('l2k5', 'l1k5'))
QUALITY_METRICS = ('recall_at6', 'precision_atk', 'exact_six_set',
                   'all_predicted_correct', 'fallback_fraction')
SCOPES = {'all_2_26': tuple(range(2, 27)), 'common_3_26': tuple(range(3, 27)),
          'boundary_2': (2,)}


def _campaign():
    from . import cpu_klook_24g
    return cpu_klook_24g


def parameters(arm):
    if arm not in ARMS: raise ValueError('Unknown prediction arm')
    return (0, 0) if arm == 'demand' else (int(arm[1]), int(arm[-1]))


def _read_details(marker):
    receipt = read_json(marker)
    path, events = marker.parent/'trial.json', marker.parent/'events.json.gz'
    if (not receipt.get('passed') or receipt.get('trial_sha256') != sha_file(path)
            or receipt.get('events_sha256') != sha_file(events)):
        raise ValueError('Trial/event receipt SHA differs')
    with gzip.open(events, 'rt') as stream: detail = json.load(stream)
    return receipt, read_json(path), detail


def quality_rows(detail, steps, arm):
    """Score exact physical Token/layer coordinates against native demands."""
    if arm == 'demand':
        if detail['prediction_events'] or detail['gate_events']:
            raise ValueError('Demand arm executed a predictor')
        return [], None
    distance, k = parameters(arm)
    truth = {}
    for row in detail['demand_events']:
        if row['phase'] != 'decode': continue
        key = row['step'], row['layer']
        expert = row['expert']
        if type(expert) is not int or not 0 <= expert < 64:
            raise ValueError('Invalid native expert')
        selected = truth.setdefault(key, set())
        if expert in selected: raise ValueError('Duplicate native expert demand')
        selected.add(expert)
    native_grid = {(step, layer) for step in range(steps) for layer in range(1, 27)}
    if set(truth) != native_grid or any(len(v) != 6 for v in truth.values()):
        raise ValueError('Native Top6 physical coverage differs')
    gates = {(r['step'], r['target']): r for r in detail['gate_events']}
    grid = {(step, layer) for step in range(steps) for layer in range(2, 27)}
    if len(gates) != len(detail['gate_events']) or set(gates) != grid:
        raise ValueError('Prediction Gate grid differs')
    scores, signature = [], {}
    for event in detail['prediction_events']:
        key = event['step'], event['layer']
        ids = event['ids']
        if (key not in grid or key in signature or len(ids) != k or len(set(ids)) != k
                or any(type(e) is not int or not 0 <= e < 64 for e in ids)):
            raise ValueError('Prediction grid or Top-k uniqueness differs')
        gate = gates[key]
        if set(gate.get('predicted_ids', ())) != set(ids) or set(map(int, gate['actions'])) != set(ids):
            raise ValueError('Predicted IDs and actual prefetch plan differ')
        lead = 1 if key[1] == 2 else distance
        if (event.get('distance', 1 if distance == 1 else None) != lead
                or event.get('source_layer', key[1]-1 if distance == 1 else None) != key[1]-lead):
            raise ValueError('Prediction used the wrong lookahead source')
        selected = set(ids); real = truth[key]; intersection = len(selected & real)
        signature[key] = (event['candidate'], event['fallback_reason'], tuple(sorted(ids)),
                          event.get('intermediate_candidate'), event.get('intermediate_fallback_reason'))
        scores.append({'step': key[0], 'target_layer': key[1], 'scope': 'cold' if key[0] == 0 else 'main',
            'recall_at6': intersection/6, 'precision_atk': intersection/k,
            'exact_six_set': float(selected == real),
            'all_predicted_correct': float(selected <= real),
            'fallback_fraction': float(event['fallback_reason'] is not None)})
    if set(signature) != grid: raise ValueError('Prediction event coverage differs')
    return scores, signature


def load_trial(marker, setup, identity, arm, rnd):
    proof, row, detail = _read_details(marker)
    mode = MODES[arm]
    if (proof.get('identity') != identity or row.get('mode') != mode
            or row.get('execution_arm') != arm or row.get('request_id') != proof.get('id')):
        raise ValueError('Trial coordinates or frozen identity differ')
    row = dict(row, round=rnd, arm=arm)
    steps = row['decode_steps']
    if type(steps) is not int or steps < 1: raise ValueError('Real decode steps required')
    for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
        if not row.get(key): raise ValueError('Missing native result')
    if len(row['generated_token_ids']) != steps+1: raise ValueError('Generated/decode count differs')
    allocation = setup['allocation']
    if (allocation['gpu_slot_count'] != SLOTS or allocation['gpu_slot_payload_bytes'] != SLOTS*EXPERT_BYTES
            or row['sampled_gpu_peak_bytes'] >= LIMIT):
        raise ValueError('Frozen24GB expert capacity or sampled target differs')
    expected = 0 if mode == 'demand' else steps*25
    if len(detail['prediction_events']) != expected or len(detail['gate_events']) != expected:
        raise ValueError('Prediction count differs')
    samples = {}
    for label, left in (('id_ready_ms', 'enqueued_ns'), ('worker_ms', 'worker_started_ns')):
        values = [(e['cpu_result_ready_ns']-e[left])/1e6 for e in detail['prediction_events']]
        if any(not math.isfinite(v) or v < 0 for v in values): raise ValueError('Invalid CPU-ready duration')
        samples[label] = values
    samples['queue_ms'] = [e['queue_wait_ns']/1e6 for e in detail['prediction_events']]
    if any(not math.isfinite(v) or v < 0 for v in samples['queue_ms']): raise ValueError('Invalid queue duration')
    row['late_fraction'] = (statistics.mean(bool(g['deadline_passed']) for g in detail['gate_events'])
                            if expected else None)
    transfers = detail['transfers']
    decode = [e for e in transfers if e['phase'] == 'decode']
    prefill = [e for e in transfers if e['phase'] == 'prefill']
    counter, phase_rows, layer_rows = counts.transfer_counts(detail)
    row.update(counter, decode_ms_token=row['decode_ms']/steps,
        decode_h2d_stream_ms=sum(e['gpu_stream_ms'] for e in decode),
        decode_acquire_wall_ms=sum(e['acquire_wall_ns'] for e in detail['demand_events'] if e['phase'] == 'decode')/1e6,
        pinned_expert_payload_bytes=setup['pinned_expert_bytes'],
        pinned_input_payload_bytes=setup['pinned_snapshot_bytes'], gpu_input_payload_bytes=setup['gpu_snapshot_bytes'])
    row['decode_acquire_ms_token'] = row['decode_acquire_wall_ms']/steps
    cache.metrics._finite(row, (*cache.metrics.MEAN_KEYS, *cache.metrics.PEAK_KEYS))
    if (not math.isfinite(row['actual_trial_wall_ms']) or row['actual_trial_wall_ms'] < row['request_ms']):
        raise ValueError('Actual call-through-return timing differs')
    if arm == 'demand':
        if any(e.get('completion_event_count') != 2 for e in transfers):
            raise ValueError('Selected LRU completion path differs')
        if counter['total_prefetch_copies']: raise ValueError('Demand copied speculative experts')
    else:
        if any('completion_event_count' in e for e in transfers):
            raise ValueError('CPU arm completion path differs')
        inputs = (row.get('queue') or {}).get('inputs') or {}
        if (inputs.get('d2h_logical_vectors') != 53*steps or inputs.get('d2h_packets') != 26*steps
                or inputs.get('d2h_copy_calls') != 26*steps or inputs.get('d2h_fallback_packets') != 0
                or inputs.get('d2h_input_bytes') != 217088*steps
                or setup['gpu_snapshot_bytes'] != 20185088 or setup['pinned_snapshot_bytes'] != 20185088):
            raise ValueError('Actual53-vector input path differs')
    extra = helpers._d2h(row)
    inputs = (row.get('queue') or {}).get('inputs') or {}
    extra['d2h_input_bytes'] = inputs.get('d2h_input_bytes')
    measured = inputs.get('d2h_prepare_wall_ns')
    extra['d2h_input_prepare_ms'] = None if measured is None else measured/1e6
    if mode != 'demand':
        if type(measured) not in (int, float) or not math.isfinite(measured) or measured <= 0:
            raise ValueError('Actual input prepare measurement missing')
        extra['d2h_outer_prepare_ms'] = measured/1e6
    row.update(extra)
    quality, signature = quality_rows(detail, steps, arm)
    return row, samples, {'trial': str(marker.parent/'trial.json'), 'trial_sha256': proof['trial_sha256'],
        'events': str(marker.parent/'events.json.gz'), 'events_sha256': proof['events_sha256']}, detail, quality, signature, phase_rows, layer_rows


def collect(root=ROOT):
    root = Path(root); cfg = root/'run_config.json'
    if not cfg.exists(): return {'complete': False, 'missing': ['run_config.json'], 'trials': []}
    config = read_json(cfg)
    if config.get('mode_by_arm') != MODES or config.get('sample_limit') != LIMIT or config.get('slots') != SLOTS:
        raise ValueError('Frozen arm/capacity configuration differs')
    expected_ids = cache.metrics._expected_ids(); campaign = _campaign()
    trials, samples, verified, setups, releases, groups, quality = [], [], [], [], [], [], []
    transfer_rows, layer_rows, missing, signatures, references, containers = [], [], [], {}, {}, set()
    unique = {arm: {phase: set() for phase in ('prefill', 'decode', 'total')} for arm in ARMS}
    from .cpu_executor_system import checked_native_counts
    for arm in ARMS:
        mode = MODES[arm]
        for rnd in range(3):
            base = root/arm/'timing'/mode/str(rnd); seal = base/'release_complete.json'
            if not seal.exists(): missing.append(str(seal.relative_to(root))); continue
            release, group = read_json(seal), read_json(base/'complete.json')
            identity = digest({'identity': config['identity'], 'arm': arm, 'stage': 'timing', 'mode': mode, 'round': rnd})
            if (not release.get('passed') or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(base/'complete.json')
                    or not group.get('passed') or group.get('identity') != identity
                    or not group.get('resources_closed') or group.get('stage') != 'timing'
                    or group.get('mode') != mode or group.get('round') != rnd or group.get('requests') != 5):
                raise ValueError('Timing group/release identity differs')
            attempt = Path(release['attempt']); outer = read_json(attempt/'complete.json'); freed = read_json(attempt/'release.json')
            container = outer.get('container_id')
            if (not outer.get('passed') or outer.get('exit_code') != 0 or not freed.get('released')
                    or not freed.get('gpu_release', {}).get('verified') or not container
                    or container != freed.get('container_id') or container in containers):
                raise ValueError('Owned GPU exit/release differs')
            containers.add(container); setup_path = base/'setup.json'; setup = read_json(setup_path)
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup_path), 'sha256': sha_file(setup_path),
                'model_load_seconds': setup['model_load_seconds'], 'history_setup_seconds': setup['history_setup_seconds'],
                'allocation': setup['allocation'], 'gpu_snapshot_bytes': setup['gpu_snapshot_bytes'],
                'pinned_snapshot_bytes': setup['pinned_snapshot_bytes']})
            groups.append({'arm': arm, 'round': rnd, 'warmup_ms': group['warmup_ms'],
                'continuous_wall_including_warmup_ms': group['continuous_wall_including_warmup_ms']})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
            markers = sorted(base.glob('*/complete.json')); ids = []
            if len(markers) != 5: raise ValueError('Exactly5 formal requests per group required')
            for marker in markers:
                row, sample, proof, detail, qrows, signature, phases, layers = load_trial(marker, setup, identity, arm, rnd)
                checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
                key = arm, row['request_id']
                if arm != 'demand':
                    if key in signatures and signatures[key] != signature:
                        raise ValueError('Same-method predictions changed across rounds')
                    signatures[key] = signature
                    if key not in references: references[key] = campaign.prediction_reference(*key)
                    for e in detail['prediction_events']:
                        ref = references[key][e['step'], e['layer']]
                        if (e['candidate'] != ref['candidate'] or e['fallback_reason'] != ref['fallback_reason']
                                or set(e['ids']) != set(ref['predicted_experts'])):
                            raise ValueError('Live prediction differs from CPU accuracy reference')
                label = {'arm': arm, 'request_id': row['request_id'], 'round': rnd}
                quality.extend(dict(label, **q) for q in qrows)
                transfer_rows.extend(dict(label, **q) for q in phases)
                layer_rows.extend(dict(label, **q) for q in layers)
                for t in detail['transfers']:
                    value = (t['layer'], t['expert']); unique[arm][t['phase']].add(value); unique[arm]['total'].add(value)
                trials.append(row); samples.append(dict(label, **sample)); verified.append({'arm': arm, **proof}); ids.append(row['request_id'])
            if tuple(sorted(ids)) != expected_ids: raise ValueError('Frozen5-request population differs')
    if missing: return {'complete': False, 'missing': missing, 'sealed_trial_count': len(trials), 'trials': []}
    if len(trials) != 75 or len(releases) != 15: raise ValueError('All75 formal requests and15 releases required')
    for rid in expected_ids:
        part = [r for r in trials if r['request_id'] == rid]
        for name in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(r[name] != part[0][name] for r in part[1:]): raise ValueError('Native generation/routing differs')
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
        'request_ids': expected_ids, 'identity': config['identity'], 'config_sha256': sha_file(cfg),
        'setups': setups, 'release_receipts': releases, 'worker_groups': groups, 'quality_events': quality,
        'transfer_rows': transfer_rows, 'layer_rows': layer_rows,
        'global_unique_counts': {a: {p: len(v) for p, v in parts.items()} for a, parts in unique.items()}}


@contextmanager
def namespace():
    old = cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS
    cache.ARMS, cache.MODES, cache.COMPARISONS = ARMS, MODES, COMPARISONS
    cache.MEAN_KEYS = tuple(dict.fromkeys((*old[3], *counts.COUNT_KEYS)))
    cache.OPTIONAL_KEYS = counts.OPTIONAL_KEYS
    try: yield
    finally: cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS = old


def aggregate_quality(data):
    """Equal rounds, target layers and requests; deterministic repeats stay repeats."""
    layers, requests, groups = [], [], []
    buckets = {}
    for row in data['quality_events']:
        key = row['arm'], row['request_id'], row['scope'], row['target_layer'], row['round']
        bucket = buckets.setdefault(key, [0]+[0.]*len(QUALITY_METRICS))
        bucket[0] += 1
        for i, name in enumerate(QUALITY_METRICS, 1): bucket[i] += row[name]
    for arm in ARMS[1:]:
        for rid in data['request_ids']:
            for phase in ('main', 'cold'):
                layer_values = {}
                for layer in range(2, 27):
                    per_round = []
                    number = 0
                    for rnd in range(3):
                        part = buckets.get((arm, rid, phase, layer, rnd))
                        if part is None: continue
                        number += part[0]
                        per_round.append({m: part[i]/part[0] for i, m in enumerate(QUALITY_METRICS, 1)})
                    if per_round:
                        if len(per_round) != 3: raise ValueError('Quality round coverage differs')
                        avg = {m: statistics.mean(r[m] for r in per_round) for m in QUALITY_METRICS}
                        layer_values[layer] = avg
                        layers.append({'arm': arm, 'request_id': rid, 'scope': phase,
                            'target_layer': layer, 'recorded_events': number, **avg})
                for region, wanted in SCOPES.items():
                    if not layer_values: continue
                    if any(l not in layer_values for l in wanted): raise ValueError('Quality layer coverage differs')
                    requests.append({'arm': arm, 'request_id': rid, 'scope': phase, 'region': region,
                        **{m: statistics.mean(layer_values[l][m] for l in wanted) for m in QUALITY_METRICS}})
        for phase in ('main', 'cold'):
            for region in SCOPES:
                part = [r for r in requests if r['arm'] == arm and r['scope'] == phase and r['region'] == region]
                if not part: continue
                if len(part) != 5: raise ValueError('Quality must retain all5 timing requests')
                groups.append({'arm': arm, 'scope': phase, 'region': region, 'requests': 5,
                    **{m: statistics.mean(r[m] for r in part) for m in QUALITY_METRICS}})
    paired = {}
    for left, right in COMPARISONS:
        if right == 'demand': continue
        for phase in ('main', 'cold'):
            for region in SCOPES:
                a = {r['request_id']: r for r in requests if (r['arm'], r['scope'], r['region']) == (left, phase, region)}
                b = {r['request_id']: r for r in requests if (r['arm'], r['scope'], r['region']) == (right, phase, region)}
                if not a: continue
                paired[left+'_minus_'+right+'/'+phase+'/'+region] = {
                    m: {'mean': statistics.mean(a[r][m]-b[r][m] for r in data['request_ids']),
                        '95ci': cache.metrics.paired_ci([a[r][m]-b[r][m] for r in data['request_ids']])}
                    for m in QUALITY_METRICS}
    return layers, requests, groups, paired


def report(root=ROOT):
    root = Path(root); campaign = _campaign(); data = collect(root)
    campaign.space(2 << 20); out = root/'report'; out.mkdir(parents=True, exist_ok=True)
    if not data['complete']:
        result = {'passed': False, 'complete': False, 'missing': data['missing'],
                  'sealed_trial_count': data.get('sealed_trial_count', 0), 'at': now()}
        atomic_json(out/'summary.json', result)
        (out/'summary.md').write_text('75次正式请求及15组释放尚未完成，未发布部分性能均值。\n')
        return result
    with namespace(): requests, groups, paired = cache.aggregate(data)
    qlayers, qrequests, qgroups, qpaired = aggregate_quality(data)
    by_layer = []
    for arm in ARMS[1:]:
        for scope in ('main', 'cold'):
            for layer in range(2, 27):
                part = [r for r in qlayers if (r['arm'], r['scope'], r['target_layer']) == (arm, scope, layer)]
                if not part: continue
                if len(part) != 5: raise ValueError('Quality per-layer request coverage differs')
                by_layer.append({'arm': arm, 'scope': scope, 'target_layer': layer, 'requests': 5,
                    'recorded_events': sum(r['recorded_events'] for r in part),
                    **{m: statistics.mean(r[m] for r in part) for m in QUALITY_METRICS}})
    totals = []
    for arm in ARMS:
        part = [r for r in data['trials'] if r['arm'] == arm]
        row = {'arm': arm, 'request_runs': 15}
        for phase in ('prefill', 'decode', 'total'):
            for key in ('h2d_count', 'h2d_bytes', 'demand_copies', 'prefetch_copies'):
                row[phase+'_'+key] = sum(r[phase+'_'+key] for r in part)
            row[phase+'_unique_experts_across_all_runs'] = data['global_unique_counts'][arm][phase]
        totals.append(row)
    clock = root/'campaign_clock.json'
    wall = {'controller_clock': read_json(clock) if clock.exists() else None,
        'controller_clock_sha256_at_report': sha_file(clock) if clock.exists() else None,
        'formal_request_call_wall_ms_sum': sum(r['actual_trial_wall_ms'] for r in data['trials']),
        'worker_continuous_including_warmup_ms_sum': sum(r['continuous_wall_including_warmup_ms'] for r in data['worker_groups']),
        'worker_warmup_ms_sum': sum(r['warmup_ms'] for r in data['worker_groups']),
        'model_load_seconds_sum': sum(r['model_load_seconds'] for r in data['setups']),
        'history_setup_seconds_sum': sum(r['history_setup_seconds'] for r in data['setups']),
        'scope': '75actual calls,15sequential workers; overlapping setup/warmup/wall fields are not additive.'}
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 75, 'release_groups': 15,
        'groups': groups, 'paired': paired, 'quality_timing_panel': qgroups, 'quality_paired': qpaired,
        'accuracy_evidence': campaign.accuracy_evidence(), 'physical_transfer_totals': totals,
        'whole_campaign': wall, 'verified': data['verified'], 'setup_evidence': data['setups'],
        'release_receipts': data['release_receipts'], 'native_generation_and_routing_equal': True,
        'predictions_equal_method_specific_cpu_reference': True,
        'capacity': {'sampled_target_bytes': LIMIT, 'expert_slots': SLOTS, 'expert_payload_bytes': SLOTS*EXPERT_BYTES},
        'quality_scope': 'Fixed5 timing requests,3deterministic repeats; main excludes decode0. Independent50request CPU panel is separately referenced.',
        'metric_definition': 'Recall@6=intersection/6; Precision@k=intersection/k. Exact native6-set equality is necessarily zero for k5. All-predicted-correct is a separate subset metric.',
        'time_scope': 'CPU-ready completion and actual live-call return remain measured; overlaps are not additive. 24GB is a sampled target, not an instantaneous hard cap.',
        'at': now()}
    for name, rows in [('summary.csv', groups), ('by_request.csv', requests), ('trials.csv', data['trials']),
                       ('quality_by_request_layer.csv', qlayers), ('quality_by_request.csv', qrequests),
                       ('quality_by_layer.csv', by_layer), ('quality_summary.csv', qgroups), ('expert_transfer_totals.csv', totals),
                       ('expert_transfer_counts_by_trial.csv', data['transfer_rows']),
                       ('expert_transfer_counts_by_layer.csv', data['layer_rows']), ('setup.csv', data['setups'])]:
        helpers._csv(out/name, rows)
    atomic_json(out/'whole_campaign.json', wall)
    lines = ['# 24 GB下Top5／Top6与提前一层／两层：同轮对照', '',
        '同一固定5题，每方法3轮，共75次正式请求和15组资源释放；真实模型始终原生Top6。895个长期专家槽、同一pinned CPU权重来源，逐请求逻辑冷启动。',
        '预测Top5按完整gamma-only分数选5个，不是截取旧unordered Top6列表；因此Recall@6理论上限为5/6。两层法在目标2保留一层边界，目标3–26提前两层。', '',
        '| 方法 | 主集3–26 Recall@6 | Precision@k | 完整6集合命中 | 预测候选全正确 | 完整请求ms | decode ms/Token | decode按需/预取 | 总H2D GB/请求 | ID均值/P95 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        q = next((r for r in qgroups if (r['arm'], r['scope'], r['region']) == (g['arm'], 'main', 'common_3_26')), None)
        metrics = '不预测 | 不预测 | 不预测 | 不预测' if q is None else ' | '.join(f"{100*q[m]:.3f}%" for m in QUALITY_METRICS[:4])
        timing = '不运行' if q is None else f"{g['id_ready_ms_event_mean']:.3f}/{g['id_ready_ms_p95']:.3f}"
        lines.append(f"| {LABELS[g['arm']]} | {metrics} | {g['actual_trial_wall_ms']:.2f} | {g['decode_ms_token']:.3f} | {g['decode_demand_copies']:.1f}/{g['decode_prefetch_copies']:.1f} | {g['total_h2d_bytes']/1e9:.3f} | {timing} |")
    for left, right in COMPARISONS:
        d = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines += ['', f"{LABELS[left]}−{LABELS[right]}：{d['mean']:+.2f}ms，请求级2000次配对bootstrap95%区间[{d['95ci'][0]:+.2f},{d['95ci'][1]:+.2f}]ms。"]
    lines += ['', '表中质量仅属于固定5题计时子集；50题准确率与serial/actor正确性面板通过accuracy_evidence独立引用，不把三轮重复当15个独立题目。',
        '逐层文件分别保存decode0冷启动与排除decode0主集，以及目标2边界、共同目标3–26和全部2–26汇总。',
        '按需与预取搬运均按一个完整专家计数；错误目标预取不直接等同永远未被后续Token使用。',
        '入口ready/inflight是CPU获取时的缓存观察，不是GPU实际停顿；CPU服务、H2D事件括号和墙钟可能重叠，不相加归因。',
        '24GB为十进制采样目标，不是瞬时硬隔离。旧13GB或上一轮24GB结果只作历史参考，不加入本轮配对统计。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    outputs = ('summary.md', 'summary.json', 'summary.csv', 'by_request.csv', 'trials.csv',
        'quality_by_request_layer.csv', 'quality_by_request.csv', 'quality_by_layer.csv', 'quality_summary.csv',
        'expert_transfer_totals.csv', 'expert_transfer_counts_by_trial.csv',
        'expert_transfer_counts_by_layer.csv', 'setup.csv', 'whole_campaign.json')
    atomic_json(out/'publication.json', {'passed': True, 'identity': data['identity'],
        'outputs': {name: sha_file(out/name) for name in outputs}, 'at': now()})
    return result
