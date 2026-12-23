"""CPU-only schema recovery for the sealed global/layer LRU measurements.

This module reads complete receipts only. It never initializes CUDA, imports
numerical runtimes, launches workers, or re-runs the 50-request CPU panel.
The original report incorrectly required counters absent from the actual raw
trial schema. All physics, identity and reference checks are retained here;
physical counters are reconstructed from the sealed transfer events.
"""
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_cache_report as cache
from . import cpu_incremental_timing_report as counts
from . import cpu_overlap_report as helpers

ROOT = Path('/opt/moe/data/results/deepseek_layer_lru_13g_v1')
ARMS = ('global_demand', 'global_prefetch', 'layer_demand', 'layer_prefetch')
MODES = {arm: 'demand' if arm.endswith('_demand') else 'background' for arm in ARMS}
LABELS = {'global_demand': '全局LRU按需', 'global_prefetch': '全局LRU＋一层Top6预取',
          'layer_demand': '层内LRU按需', 'layer_prefetch': '层内LRU＋一层Top6预取'}
COMPARISONS = (('global_prefetch', 'global_demand'), ('layer_prefetch', 'layer_demand'),
               ('layer_demand', 'global_demand'), ('layer_prefetch', 'global_prefetch'),
               ('layer_prefetch', 'global_demand'))
LIMIT = 13_000_000_000
SLOTS = 256
EXPERT_BYTES = counts.EXPERT_BYTES
LAYER_SLOTS = {str(layer): 10 if layer <= 22 else 9 for layer in range(1, 27)}
PARENT_IDENTITY = '7c684d57a5530c239671a4aeb62ca5822f910032998f87078a049901c5340111'


def _campaign():
    from . import layer_lru_13g
    return layer_lru_13g


def expected_layout(arm):
    if arm not in ARMS: raise ValueError('Unknown cache arm')
    policy = arm.split('_')[0]
    return {'policy': policy, 'layer_slot_counts': LAYER_SLOTS if policy == 'layer' else {},
        'slot_arena': 'contiguous_single_arena', 'slot_count': SLOTS,
        'unique_storage_bytes': SLOTS*EXPERT_BYTES, 'unique_storage_count': 1}


def check_layout(value, arm):
    expected = expected_layout(arm)
    if not isinstance(value, dict) or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('Cache policy, layer quotas or unique contiguous arena differs')
    return value


def _read_trial(marker, setup, identity, arm, rnd):
    receipt = read_json(marker); path = marker.parent/'trial.json'; event_path = marker.parent/'events.json.gz'
    if (not receipt.get('passed') or receipt.get('identity') != identity
            or receipt.get('trial_sha256') != sha_file(path)
            or receipt.get('events_sha256') != sha_file(event_path)):
        raise ValueError('Trial/event receipt identity or SHA differs')
    row = read_json(path); mode = MODES[arm]; steps = row['decode_steps']
    if (row.get('mode') != mode or row.get('execution_arm') != arm
            or row.get('request_id') != receipt.get('id')
            or type(steps) is not int or not 1 <= steps <= 64):
        raise ValueError('Trial coordinates or real decode count differs')
    for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
        if not row.get(key): raise ValueError('Missing native result')
    if len(row['generated_token_ids']) != steps+1: raise ValueError('Generated/decode count differs')
    allocation = setup['allocation']
    if (allocation['gpu_slot_count'] != SLOTS or allocation['gpu_slot_payload_bytes'] != SLOTS*EXPERT_BYTES
            or not isinstance(row.get('sampled_gpu_peak_bytes'), (int, float))
            or not 0 <= row['sampled_gpu_peak_bytes'] < LIMIT):
        raise ValueError('13GB sampled target or physical256-slot capacity differs')
    check_layout(setup.get('cache_layout'), arm); check_layout(row.get('cache_layout'), arm)
    if row['cache_layout'] != setup['cache_layout']: raise ValueError('Setup/trial cache layout differs')
    with gzip.open(event_path, 'rt') as stream: detail = json.load(stream)
    truth = {}
    for e in detail['demand_events']:
        if e['phase'] != 'decode': continue
        key = e['step'], e['layer']; expert = e['expert']; values = truth.setdefault(key, set())
        if type(expert) is not int or not 0 <= expert < 64 or expert in values:
            raise ValueError('Duplicate or invalid native expert')
        values.add(expert)
    grid = {(step, layer) for step in range(steps) for layer in range(1, 27)}
    if set(truth) != grid or any(len(v) != 6 for v in truth.values()):
        raise ValueError('Native Top6 physical coverage differs')
    signature = {}
    expected = steps*25 if mode == 'background' else 0
    if len(detail['prediction_events']) != expected or len(detail['gate_events']) != expected:
        raise ValueError('Exactly25 one-layer predictions per decode required')
    gates = {(e['step'], e['target']): e for e in detail['gate_events']}
    predicted_grid = {(step, layer) for step in range(steps) for layer in range(2, 27)}
    if mode == 'background' and (set(gates) != predicted_grid or len(gates) != expected):
        raise ValueError('Prediction Gate grid differs')
    for e in detail['prediction_events']:
        key = e['step'], e['layer']; ids = e['ids']
        if (key not in predicted_grid or key in signature or len(ids) != 6 or len(set(ids)) != 6
                or any(type(x) is not int or not 0 <= x < 64 for x in ids)
                or e.get('distance', 1) != 1 or e.get('source_layer', key[1]-1) != key[1]-1):
            raise ValueError('Prediction grid, source or nativeTop6 budget differs')
        g = gates[key]
        if set(g.get('predicted_ids', ())) != set(ids) or set(map(int, g['actions'])) != set(ids):
            raise ValueError('Prediction IDs and prefetch plan differ')
        signature[key] = e['candidate'], e['fallback_reason'], tuple(sorted(ids))
    if mode == 'background' and set(signature) != predicted_grid: raise ValueError('Prediction coverage differs')
    samples = {}
    for label, start in (('id_ready_ms', 'enqueued_ns'), ('worker_ms', 'worker_started_ns')):
        samples[label] = [(e['cpu_result_ready_ns']-e[start])/1e6 for e in detail['prediction_events']]
    samples['queue_ms'] = [e['queue_wait_ns']/1e6 for e in detail['prediction_events']]
    if any(not math.isfinite(x) or x < 0 for values in samples.values() for x in values):
        raise ValueError('Invalid CPU-ready/queue duration')
    counter, phases, layers = counts.transfer_counts(detail)
    # Raw production trials contain no pre-aggregated copy counters. Compare
    # every counter that is actually present, including partial schemas; never
    # manufacture zero for an absent measurement or ignore a conflicting field.
    present = tuple(key for key in counter if key in row)
    for key in present:
        if row[key] != counter[key]: raise ValueError('Independent physical expert-copy count differs: '+key)
    row['counter_source'] = 'raw_transfer_events'
    row['trial_counter_crosscheck'] = ('complete' if len(present) == len(counter)
                                      else 'partial' if present else 'not_present')
    row['trial_counter_keys_present'] = list(present)
    if mode == 'demand':
        if counter['total_prefetch_copies'] or any(e.get('completion_event_count') != 2 for e in detail['transfers']):
            raise ValueError('Demand executed prefetch or changed selected completion path')
    else:
        if any('completion_event_count' in e for e in detail['transfers']):
            raise ValueError('CPU prefetch changed selected completion path')
        inp = (row.get('queue') or {}).get('inputs') or {}
        if (inp.get('d2h_logical_vectors') != 53*steps or inp.get('d2h_packets') != 26*steps
                or inp.get('d2h_copy_calls') != 26*steps or inp.get('d2h_fallback_packets') != 0
                or inp.get('d2h_input_bytes') != 217088*steps
                or setup['gpu_snapshot_bytes'] != 20185088 or setup['pinned_snapshot_bytes'] != 20185088):
            raise ValueError('Actual53-vector input or77-row snapshot capacity differs')
    row.update(counter, arm=arm, round=rnd, decode_ms_token=row['decode_ms']/steps,
        decode_h2d_stream_ms=sum(e['gpu_stream_ms'] for e in detail['transfers'] if e['phase'] == 'decode'),
        decode_acquire_wall_ms=sum(e['acquire_wall_ns'] for e in detail['demand_events'] if e['phase'] == 'decode')/1e6,
        pinned_expert_payload_bytes=setup['pinned_expert_bytes'],
        pinned_input_payload_bytes=setup['pinned_snapshot_bytes'], gpu_input_payload_bytes=setup['gpu_snapshot_bytes'])
    row['decode_acquire_ms_token'] = row['decode_acquire_wall_ms']/steps
    row['late_fraction'] = statistics.mean(bool(g['deadline_passed']) for g in detail['gate_events']) if expected else None
    cache.metrics._finite(row, (*cache.metrics.MEAN_KEYS, *cache.metrics.PEAK_KEYS))
    if not math.isfinite(row['actual_trial_wall_ms']) or row['actual_trial_wall_ms'] < row['request_ms']:
        raise ValueError('Actual call-through-return wall differs')
    extra = helpers._d2h(row); inp = (row.get('queue') or {}).get('inputs') or {}
    prepare = inp.get('d2h_prepare_wall_ns'); extra['d2h_input_bytes'] = inp.get('d2h_input_bytes')
    extra['d2h_input_prepare_ms'] = None if prepare is None else prepare/1e6
    if mode == 'background':
        if type(prepare) not in (int, float) or not math.isfinite(prepare) or prepare <= 0:
            raise ValueError('Actual CPU input preparation measurement missing')
        extra['d2h_outer_prepare_ms'] = prepare/1e6
    row.update(extra)
    proof = {'arm': arm, 'trial': str(path), 'trial_sha256': receipt['trial_sha256'],
        'events': str(event_path), 'events_sha256': receipt['events_sha256']}
    return row, samples, proof, detail, signature, phases, layers


def collect(root=ROOT):
    root = Path(root); cfg = root/'run_config.json'
    if not cfg.exists(): return {'complete': False, 'missing': ['run_config.json'], 'trials': []}
    config = read_json(cfg)
    if config.get('identity') != PARENT_IDENTITY:
        raise ValueError('Schema recovery only accepts its sealed parent identity')
    parent_report = Path(__file__).with_name('layer_lru_13g_report.py')
    if (config.get('sources') or {}).get('layer_lru_13g_report.py') != sha_file(parent_report):
        raise ValueError('Frozen parent report source SHA differs')
    if config.get('mode_by_arm') != MODES or config.get('sample_limit') != LIMIT or config.get('slots') != SLOTS:
        raise ValueError('Frozen fourarm/13GB configuration differs')
    expected_ids = cache.metrics._expected_ids(); campaign = _campaign()
    trials, samples, verified, setups, releases, group_rows = [], [], [], [], [], []
    transfers, layers, missing, signatures, references, containers = [], [], [], {}, {}, set()
    unique = {a: {p: set() for p in ('prefill', 'decode', 'total')} for a in ARMS}
    from .cpu_executor_system import checked_native_counts
    for arm in ARMS:
        mode = MODES[arm]
        for rnd in range(3):
            base = root/arm/'timing'/mode/str(rnd); seal = base/'release_complete.json'
            if not seal.exists(): missing.append(str(seal.relative_to(root))); continue
            release = read_json(seal); group = read_json(base/'complete.json')
            identity = digest({'identity': config['identity'], 'arm': arm, 'stage': 'timing', 'mode': mode, 'round': rnd})
            if (not release.get('passed') or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(base/'complete.json')
                    or not group.get('passed') or group.get('identity') != identity or not group.get('resources_closed')
                    or group.get('stage') != 'timing' or group.get('mode') != mode
                    or group.get('round') != rnd or group.get('requests') != 5):
                raise ValueError('Timing group/release identity differs')
            attempt = Path(release['attempt']); outer = read_json(attempt/'complete.json'); freed = read_json(attempt/'release.json')
            container = outer.get('container_id')
            if (not outer.get('passed') or outer.get('exit_code') != 0 or not freed.get('released')
                    or not freed.get('gpu_release', {}).get('verified') or not container
                    or container != freed.get('container_id') or container in containers):
                raise ValueError('Owned GPU exit/release differs')
            containers.add(container); setup_path = base/'setup.json'; setup = read_json(setup_path)
            check_layout(setup.get('cache_layout'), arm)
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup_path), 'sha256': sha_file(setup_path),
                'allocation': setup['allocation'], 'cache_layout': setup['cache_layout'],
                'model_load_seconds': setup['model_load_seconds'], 'history_setup_seconds': setup['history_setup_seconds'],
                'gpu_snapshot_bytes': setup['gpu_snapshot_bytes'], 'pinned_snapshot_bytes': setup['pinned_snapshot_bytes']})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
            group_rows.append({'arm': arm, 'round': rnd, 'warmup_ms': group['warmup_ms'],
                'continuous_wall_including_warmup_ms': group['continuous_wall_including_warmup_ms']})
            markers = sorted(base.glob('*/complete.json')); ids = []
            if len(markers) != 5: raise ValueError('Exactly5 formal requests per group required')
            for marker in markers:
                row, sample, proof, detail, signature, phases, per_layer = _read_trial(marker, setup, identity, arm, rnd)
                checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
                rid = row['request_id']
                if mode == 'background':
                    if rid in signatures and signature != signatures[rid]:
                        raise ValueError('CPU prediction changed across cache policies or rounds')
                    signatures[rid] = signature
                    if rid not in references: references[rid] = campaign.prediction_reference(arm, rid)
                    for e in detail['prediction_events']:
                        ref = references[rid][e['step'], e['layer']]
                        if (e['candidate'] != ref['candidate'] or e['fallback_reason'] != ref['fallback_reason']
                                or set(e['ids']) != set(ref['predicted_experts'])):
                            raise ValueError('Prediction differs from sealed CPU reference')
                label = {'arm': arm, 'request_id': rid, 'round': rnd}
                trials.append(row); samples.append(dict(label, **sample)); verified.append(proof); ids.append(rid)
                transfers.extend(dict(label, **v) for v in phases); layers.extend(dict(label, **v) for v in per_layer)
                for t in detail['transfers']:
                    key = t['layer'], t['expert']; unique[arm][t['phase']].add(key); unique[arm]['total'].add(key)
            if tuple(sorted(ids)) != expected_ids: raise ValueError('Frozen5-request population differs')
    if missing: return {'complete': False, 'missing': missing, 'sealed_trial_count': len(trials), 'trials': []}
    if len(trials) != 60 or len(releases) != 12: raise ValueError('All60 requests and12 releases required')
    for rid in expected_ids:
        rows = [r for r in trials if r['request_id'] == rid]
        for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(row[key] != rows[0][key] for row in rows[1:]): raise ValueError('Native generation/routing differs')
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
        'request_ids': expected_ids, 'identity': config['identity'], 'config_sha256': sha_file(cfg),
        'setups': setups, 'release_receipts': releases, 'worker_groups': group_rows,
        'transfer_rows': transfers, 'layer_rows': layers,
        'global_unique_counts': {a: {p: len(v) for p, v in parts.items()} for a, parts in unique.items()}}


@contextmanager
def namespace():
    old = cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS
    cache.ARMS, cache.MODES, cache.COMPARISONS = ARMS, MODES, COMPARISONS
    cache.MEAN_KEYS = tuple(dict.fromkeys((*old[3], *counts.COUNT_KEYS)))
    cache.OPTIONAL_KEYS = counts.OPTIONAL_KEYS
    try: yield
    finally: cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS = old


def report(root=ROOT):
    root = Path(root); campaign = _campaign(); data = collect(root)
    campaign.space(2 << 20); out = root/'report'; out.mkdir(parents=True, exist_ok=True)
    if not data['complete']:
        result = {'passed': False, 'complete': False, 'missing': data['missing'],
                  'sealed_trial_count': data.get('sealed_trial_count', 0), 'at': now()}
        atomic_json(out/'summary.json', result)
        (out/'summary.md').write_text('60次正式请求及12组资源释放尚未齐全，未发布部分性能均值。\n')
        return result
    with namespace(): requests, groups, paired = cache.aggregate(data)
    for left, right in COMPARISONS:
        a = {r['request_id']: r for r in requests if r['arm'] == left}
        b = {r['request_id']: r for r in requests if r['arm'] == right}
        for key in ('total_h2d_count', 'total_h2d_bytes', 'prefill_h2d_count', 'prefill_h2d_bytes',
                    'decode_h2d_bytes', *counts.COUNT_KEYS):
            delta = [a[r][key]-b[r][key] for r in data['request_ids']]
            paired[left+'_minus_'+right][key] = {'mean': statistics.mean(delta), '95ci': cache.metrics.paired_ci(delta)}
    totals = []
    for arm in ARMS:
        part = [r for r in data['trials'] if r['arm'] == arm]; item = {'arm': arm, 'request_runs': len(part)}
        for phase in ('prefill', 'decode', 'total'):
            for name in ('h2d_count', 'h2d_bytes', 'demand_copies', 'prefetch_copies'):
                item[phase+'_'+name] = sum(r[phase+'_'+name] for r in part)
            item[phase+'_unique_experts_across_all_runs'] = data['global_unique_counts'][arm][phase]
        totals.append(item)
    clock = root/'campaign_clock.json'
    wall = {'controller_clock': read_json(clock) if clock.exists() else None,
        'controller_clock_sha256_at_report': sha_file(clock) if clock.exists() else None,
        'formal_request_call_wall_ms_sum': sum(r['actual_trial_wall_ms'] for r in data['trials']),
        'worker_continuous_including_warmup_ms_sum': sum(r['continuous_wall_including_warmup_ms'] for r in data['worker_groups']),
        'worker_warmup_ms_sum': sum(r['warmup_ms'] for r in data['worker_groups']),
        'model_load_seconds_sum': sum(r['model_load_seconds'] for r in data['setups']),
        'history_setup_seconds_sum': sum(r['history_setup_seconds'] for r in data['setups']),
        'scope': '60actual calls,12sequential workers; setup/warmup/continuous scopes overlap and must not be added.'}
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 60, 'release_groups': 12,
        'groups': groups, 'paired': paired, 'physical_transfer_totals': totals,
        'whole_campaign': wall, 'accuracy_evidence': campaign.accuracy_evidence(),
        'verified': data['verified'], 'setup_evidence': data['setups'], 'release_receipts': data['release_receipts'],
        'native_generation_and_routing_equal': True, 'predictions_equal_sealed_cpu_reference': True,
        'capacity': {'sampled_target_bytes': LIMIT, 'expert_slots': SLOTS, 'expert_payload_bytes': SLOTS*EXPERT_BYTES,
            'slot_arena': 'contiguous_single_arena', 'layer_slot_counts': LAYER_SLOTS},
        'mean_scope': 'Three rounds averaged within each fixed request, then five requests equally. Physical totals sum15 actual calls per arm. CPU50 accuracy is separately referenced, not rerun or pooled.',
        'count_definition': 'One complete expert H2D record is one copy, not two weight-tensor copies. Unique keys mean physical(layer,expert).',
        'time_scope': 'CPU-ready ID completion and actual live-call return are measured. 13GB is sampled, not instantaneous hard isolation. Overlapping CPU/H2D/wall fields are not additive.',
        'counter_source': 'raw_transfer_events',
        'report_recovery': {'scope': 'CPU-only report-schema correction; no model execution or GPU measurement repeated.',
            'parent_identity': PARENT_IDENTITY,
            'parent_report_source_sha256': sha_file(Path(__file__).with_name('layer_lru_13g_report.py')),
            'recovery_source_sha256': sha_file(__file__),
            'recovery_test_sha256': sha_file(Path(__file__).parents[1]/'tests/test_layer_lru_13g_report_recovery.py'),
            'raw_trial_counter_schema': 'All actual transfer events are recounted; every supplied raw counter is checked, including partial schemas. Missing counters are not interpreted as zero.'},
        'at': now()}
    for name, rows in [('summary.csv', groups), ('by_request.csv', requests), ('trials.csv', data['trials']),
        ('expert_transfer_totals.csv', totals), ('expert_transfer_counts_by_trial.csv', data['transfer_rows']),
        ('expert_transfer_counts_by_layer.csv', data['layer_rows']), ('setup.csv', data['setups'])]:
        helpers._csv(out/name, rows)
    atomic_json(out/'whole_campaign.json', wall)
    lines = ['# 13 GB下全局／层内LRU与CPU预取：同轮对照', '',
        '同一固定5题，每组3轮，共60次正式请求和12组资源释放。四组共用256槽连续arena，payload 4,429,185,024字节；层内固定物理层1–22各10槽、23–26各9槽，全局组不施加层配额。',
        '真实模型始终原生Top6。CPU预取沿用增量真实残差、gamma-only、联合精确检索和单次提前一层；目标2–26预测，第1层仅按需。每请求逻辑冷缓存，物理槽跨请求复用。', '',
        '| 方法 | 完整调用ms | prefill ms | decode ms/Token | 尾排空ms | decode按需/预取 | 总H2D GB/请求 | ID均值/P95 ms | CPU RSS GB | GPU采样峰GB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        ids = '不运行' if MODES[g['arm']] == 'demand' else f"{g['id_ready_ms_event_mean']:.3f}/{g['id_ready_ms_p95']:.3f}"
        lines.append(f"| {LABELS[g['arm']]} | {g['actual_trial_wall_ms']:.2f} | {g['prefill_ms']:.2f} | {g['decode_ms_token']:.3f} | {g['tail_drain_ms']:.3f} | {g['decode_demand_copies']:.1f}/{g['decode_prefetch_copies']:.1f} | {g['total_h2d_bytes']/1e9:.3f} | {ids} | {g['cpu_rss_bytes']/1e9:.3f} | {g['sampled_gpu_peak_bytes']/1e9:.3f} |")
    for left, right in COMPARISONS:
        d = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines += ['', f"{LABELS[left]}−{LABELS[right]}：{d['mean']:+.2f}ms，2000次请求级配对bootstrap95%区间[{d['95ci'][0]:+.2f},{d['95ci'][1]:+.2f}]ms。"]
    lines += ['', '50题／80,000事件CPU准确率只读复用accuracy_evidence，未重跑；当前性能只属于固定5题×3轮，不把15次重复视为15个独立题目。',
        '本报告为CPU-only schema恢复：原始trial未包含搬运汇总字段，现从已封存transfers独立重计；任何已有字段仍严格核对。GPU测量未重复，冻结原代码与原始收据保留。',
        '逐层与prefill/decode物理搬运次数、字节及不同专家数另存；减少按需搬运不必然减少总搬运。错误目标预取不直接等于后续永不使用。',
        'ready/inflight是CPU获取时的观察，不是GPU实际停顿。CPU服务、D2H准备、H2D事件括号及墙钟可能重叠，不能简单相加或给严格因果百分比。',
        '13 GB为十进制采样目标，不是瞬时硬隔离；旧13 GB与24 GB数据只作参考，不加入本轮配对统计。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    outputs = ('summary.md', 'summary.json', 'summary.csv', 'by_request.csv', 'trials.csv',
        'expert_transfer_totals.csv', 'expert_transfer_counts_by_trial.csv',
        'expert_transfer_counts_by_layer.csv', 'setup.csv', 'whole_campaign.json')
    atomic_json(out/'publication.json', {'passed': True, 'identity': data['identity'],
        'outputs': {name: sha_file(out/name) for name in outputs}, 'at': now()})
    return result
