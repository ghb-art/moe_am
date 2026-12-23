"""Read-only30-request timing and physical expert-transfer comparison.

The two arms are selected demand LRU and the one-layer CPU predictor with
incremental real-z input. A transfer record represents one complete expert,
not the two tensor copy calls used to fill that expert's GPU slot.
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

ROOT = Path('/opt/moe/data/results/deepseek_cpu_incremental_timing_v1')
ARMS = ('demand', 'incremental')
MODES = {'demand': 'demand', 'incremental': 'background'}
LABELS = {'demand': '按需LRU', 'incremental': 'CPU增量输入后台预取'}
COMPARISONS = (('incremental', 'demand'),)
EXPERT_BYTES = 17_301_504
COUNT_KEYS = ('prefill_demand_copies', 'prefill_prefetch_copies',
              'total_demand_copies', 'total_prefetch_copies',
              'prefill_unique_experts', 'decode_unique_experts', 'total_unique_experts',
              'decode_ready_acquires', 'decode_inflight_acquires', 'decode_missing_acquires',
              'prefetch_correct_ready', 'prefetch_correct_inflight', 'prefetch_correct_missing',
              'prefetch_wrong_for_target')
OPTIONAL_KEYS = (*helpers.OPTIONAL_KEYS, 'd2h_input_bytes', 'd2h_input_prepare_ms')


def _campaign():
    from . import cpu_incremental_timing
    return cpu_incremental_timing


def _valid_number(number):
    return type(number) in (int, float) and math.isfinite(number) and number >= 0


def transfer_counts(detail):
    """Counts come only from actual completed/recorded expert H2D records."""
    transfers = detail['transfers']
    for row in transfers:
        if (row.get('phase') not in ('prefill', 'decode')
                or row.get('kind') not in ('demand', 'prefetch')
                or type(row.get('layer')) is not int or not 1 <= row['layer'] <= 26
                or type(row.get('expert')) is not int or not 0 <= row['expert'] < 64
                or (row['phase'] == 'prefill' and row.get('step') is not None)
                or (row['phase'] == 'decode' and (type(row.get('step')) is not int or row['step'] < 0))
                or not _valid_number(row.get('gpu_stream_ms'))):
            raise ValueError('Malformed actual expert-transfer record')
    result = {}
    by_phase_kind = []
    by_layer = []
    for phase in ('prefill', 'decode', 'total'):
        part = [r for r in transfers if phase == 'total' or r['phase'] == phase]
        result[phase+'_h2d_count'] = len(part)
        result[phase+'_h2d_bytes'] = len(part)*EXPERT_BYTES
        result[phase+'_unique_experts'] = len({(r['layer'], r['expert']) for r in part})
        for kind in ('demand', 'prefetch'):
            chosen = [r for r in part if r['kind'] == kind]
            result[phase+'_'+kind+'_copies'] = len(chosen)
            by_phase_kind.append({'phase': phase, 'kind': kind,
                'physical_expert_transfers': len(chosen), 'h2d_bytes': len(chosen)*EXPERT_BYTES,
                'unique_layer_expert_keys': len({(r['layer'], r['expert']) for r in chosen})})
        for layer in range(1, 27):
            chosen = [r for r in part if r['layer'] == layer]
            by_layer.append({'phase': phase, 'layer': layer,
                'physical_expert_transfers': len(chosen), 'h2d_bytes': len(chosen)*EXPERT_BYTES,
                'demand_copies': sum(r['kind'] == 'demand' for r in chosen),
                'prefetch_copies': sum(r['kind'] == 'prefetch' for r in chosen),
                'unique_experts': len({r['expert'] for r in chosen})})
    demands = [r for r in detail['demand_events'] if r['phase'] == 'decode']
    actual = {}
    for row in demands:
        key = row['step'], row['layer'], row['expert']
        state = row['state_before_acquire']
        if key in actual or state not in ('ready', 'inflight', 'missing'):
            raise ValueError('Duplicate or invalid actual decode expert demand')
        actual[key] = state
    started = {(r['step'], r['target'], int(expert)) for r in detail['gate_events']
               for expert, action in r['actions'].items() if action == 'started'}
    physical_prefetch = result['total_prefetch_copies']
    if len(started) != physical_prefetch:
        raise ValueError('Prefetch admission records differ from physical copies')
    result.update({'decode_'+state+'_acquires': sum(v == state for v in actual.values())
                   for state in ('ready', 'inflight', 'missing')})
    result['prefetch_wrong_for_target'] = sum(key not in actual for key in started)
    result.update({'prefetch_correct_'+state: sum(actual.get(key) == state for key in started)
                   for state in ('ready', 'inflight', 'missing')})
    if (sum(result['prefetch_correct_'+s] for s in ('ready', 'inflight', 'missing'))
            + result['prefetch_wrong_for_target'] != physical_prefetch):
        raise ValueError('Prefetch target/use accounting differs')
    return result, by_phase_kind, by_layer


def collect(root=ROOT):
    root = Path(root)
    config_path = root/'run_config.json'
    if not config_path.exists():
        return {'complete': False, 'missing': ['run_config.json'], 'trials': []}
    config = read_json(config_path)
    if config.get('mode_by_arm') != MODES:
        raise ValueError('Frozen incremental/LRU arm modes differ')
    expected_ids = cache.metrics._expected_ids()
    trials, samples, verified, releases, setups, group_rows = [], [], [], [], [], []
    transfer_rows, layer_rows, missing = [], [], []
    containers, signatures, reference_cache = set(), {}, {}
    unique_keys = {arm: {phase: set() for phase in ('prefill', 'decode', 'total')} for arm in ARMS}
    from .cpu_executor_system import checked_native_counts
    from .cpu_incremental_accuracy import cpu_reference
    for arm in ARMS:
        mode = MODES[arm]
        for rnd in range(3):
            base = root/arm/'timing'/mode/str(rnd)
            seal = base/'release_complete.json'
            if not seal.exists():
                missing.append(str(seal.relative_to(root)))
                continue
            release, group_path = read_json(seal), base/'complete.json'
            group = read_json(group_path)
            identity = digest({'identity': config['identity'], 'arm': arm, 'stage': 'timing',
                               'mode': mode, 'round': rnd})
            if (not release.get('passed') or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(group_path)
                    or not group.get('passed') or group.get('identity') != identity
                    or not group.get('resources_closed') or group.get('stage') != 'timing'
                    or group.get('mode') != mode or group.get('round') != rnd
                    or group.get('requests') != 5):
                raise ValueError('Timing group/release identity differs')
            attempt = Path(release['attempt'])
            outer, freed = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
            if (not outer.get('passed') or outer.get('exit_code') != 0 or not freed.get('released')
                    or not freed.get('gpu_release', {}).get('verified') or not outer.get('container_id')
                    or outer['container_id'] != freed.get('container_id')
                    or outer['container_id'] in containers):
                raise ValueError('Owned timing container exit/release differs')
            containers.add(outer['container_id'])
            setup_path = base/'setup.json'
            setup = read_json(setup_path)
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup_path),
                'sha256': sha_file(setup_path), 'model_load_seconds': setup['model_load_seconds'],
                'history_setup_seconds': setup['history_setup_seconds'],
                'gpu_snapshot_bytes': setup['gpu_snapshot_bytes'],
                'pinned_snapshot_bytes': setup['pinned_snapshot_bytes'], 'allocation': setup['allocation']})
            group_rows.append({'arm': arm, 'round': rnd, 'requests': group['requests'],
                'continuous_wall_including_warmup_ms': group['continuous_wall_including_warmup_ms'],
                'warmup_ms': group['warmup_ms']})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
            markers = sorted(base.glob('*/complete.json'))
            if len(markers) != 5:
                raise ValueError('Exactly5 formal requests per group required')
            ids = []
            for marker in markers:
                row, sample, proof = cache.metrics._load_trial(marker, setup, identity, mode, rnd)
                if row.get('execution_arm') != arm:
                    raise ValueError('Recorded arm differs')
                wall = row.get('actual_trial_wall_ms')
                if not _valid_number(wall) or wall < row['request_ms']:
                    raise ValueError('Actual call-through-return wall missing/invalid')
                checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
                event_path = marker.parent/'events.json.gz'
                signature = helpers._prediction_signature(event_path, row['decode_steps'], mode)
                with gzip.open(event_path, 'rt') as stream:
                    detail = json.load(stream)
                steps = row['decode_steps']
                if arm == 'demand':
                    if any(r.get('completion_event_count') != 2 for r in detail['transfers']):
                        raise ValueError('Selected LRU two-Event completion missing')
                    if detail['prediction_events'] or detail['gate_events']:
                        raise ValueError('LRU executed a predictor')
                else:
                    inputs = (row.get('queue') or {}).get('inputs') or {}
                    if (inputs.get('d2h_logical_vectors') != 53*steps
                            or inputs.get('d2h_copy_calls') != 26*steps
                            or inputs.get('d2h_packets') != 26*steps
                            or inputs.get('d2h_fallback_packets') != 0
                            or inputs.get('d2h_input_bytes') != 53*4096*steps
                            or setup['gpu_snapshot_bytes'] != 20_185_088
                            or setup['pinned_snapshot_bytes'] != 20_185_088):
                        raise ValueError('Incremental53-vector D2H/capacity path differs')
                    if any('completion_event_count' in r for r in detail['transfers']):
                        raise ValueError('Incremental arm changed selected background completion')
                    rid = row['request_id']
                    if rid in signatures and signatures[rid] != signature:
                        raise ValueError('Same-method predictions changed across repetitions')
                    signatures[rid] = signature
                    if rid not in reference_cache:
                        reference_cache[rid] = cpu_reference(rid)
                    for event in detail['prediction_events']:
                        ref = reference_cache[rid][event['step'], event['layer']]
                        if (event['candidate'] != ref['candidate'] or event['fallback_reason'] != ref['fallback_reason']
                                or set(event['ids']) != set(ref['predicted_experts'])):
                            raise ValueError('Live prediction differs from sealed incremental CPU reference')
                counters, phase_kind, layer_counts = transfer_counts(detail)
                for key in ('decode_h2d_count', 'prefill_h2d_count', 'total_h2d_count',
                            'decode_demand_copies', 'decode_prefetch_copies', 'total_h2d_bytes'):
                    if row[key] != counters[key]:
                        raise ValueError('Independent expert-copy count differs: '+key)
                if arm == 'demand' and counters['total_prefetch_copies']:
                    raise ValueError('LRU submitted speculative expert copies')
                extra = helpers._d2h(row)
                inputs = (row.get('queue') or {}).get('inputs') or {}
                extra['d2h_input_bytes'] = inputs.get('d2h_input_bytes')
                prepare_ns = inputs.get('d2h_prepare_wall_ns')
                extra['d2h_input_prepare_ms'] = None if prepare_ns is None else prepare_ns/1e6
                # The retained wrapper's old outer probe was bypassed when
                # incremental installed its actual prepare. Its legacy0 is
                # not a measurement. The new function independently measures
                # its full D2H preparation, ending before CPU z reconstruction.
                if arm == 'incremental':
                    if not _valid_number(prepare_ns) or prepare_ns == 0:
                        raise ValueError('Actual incremental D2H prepare wall missing')
                    extra['d2h_outer_prepare_ms'] = prepare_ns/1e6
                row.update(arm=arm, **counters, **extra)
                trials.append(row)
                samples.append({'arm': arm, 'request_id': row['request_id'], 'round': rnd, **sample})
                verified.append({'arm': arm, **proof})
                labels = {'arm': arm, 'request_id': row['request_id'], 'round': rnd}
                transfer_rows.extend(dict(labels, **r) for r in phase_kind)
                layer_rows.extend(dict(labels, **r) for r in layer_counts)
                for transfer in detail['transfers']:
                    key = transfer['layer'], transfer['expert']
                    unique_keys[arm][transfer['phase']].add(key)
                    unique_keys[arm]['total'].add(key)
                ids.append(row['request_id'])
            if tuple(sorted(ids)) != expected_ids:
                raise ValueError('Frozen5-request population differs')
    if missing:
        return {'complete': False, 'missing': missing, 'sealed_trial_count': len(trials), 'trials': []}
    if len(trials) != 30 or len(releases) != 6:
        raise ValueError('All30 formal requests and6 released groups required')
    for rid in expected_ids:
        part = [r for r in trials if r['request_id'] == rid]
        for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(row[key] != part[0][key] for row in part[1:]):
                raise ValueError('Native generation/routing changed across methods/repetitions')
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
        'request_ids': expected_ids, 'identity': config['identity'], 'config_sha256': sha_file(config_path),
        'setups': setups, 'release_receipts': releases, 'worker_groups': group_rows,
        'transfer_rows': transfer_rows, 'layer_rows': layer_rows,
        'global_unique_counts': {arm: {phase: len(keys) for phase, keys in phases.items()}
                                 for arm, phases in unique_keys.items()}}


@contextmanager
def namespace():
    previous = cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS
    cache.ARMS, cache.MODES, cache.COMPARISONS = ARMS, MODES, COMPARISONS
    cache.MEAN_KEYS = (*previous[3], *COUNT_KEYS)
    cache.OPTIONAL_KEYS = OPTIONAL_KEYS
    try:
        yield
    finally:
        cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS, cache.OPTIONAL_KEYS = previous


def totals(data):
    output = []
    for arm in ARMS:
        part = [r for r in data['trials'] if r['arm'] == arm]
        if len(part) != 15:
            raise ValueError('Exactly15 request runs per method required for totals')
        row = {'arm': arm, 'request_runs': 15,
               'formal_request_call_wall_ms_sum': sum(r['actual_trial_wall_ms'] for r in part)}
        for phase in ('prefill', 'decode', 'total'):
            for field in ('h2d_count', 'h2d_bytes', 'demand_copies', 'prefetch_copies'):
                row[phase+'_'+field] = sum(r[phase+'_'+field] for r in part)
            row[phase+'_unique_experts_across_all_runs'] = data['global_unique_counts'][arm][phase]
        output.append(row)
    return output


def whole_campaign(root, data):
    clock_path = Path(root)/'campaign_clock.json'
    clock = read_json(clock_path) if clock_path.exists() else None
    return {'controller_clock': clock, 'controller_clock_sha256_at_report': sha_file(clock_path) if clock else None,
        'controller_clock_scope': 'Snapshot at report time; campaign_clock.json is finalized after this reporting worker exits. campaign_complete.json records the final full wall and references this report.',
        'controller_wall_scope': 'Only explicit controller clock fields are authoritative; waiting is not inferred from request sums.',
        'formal_request_call_wall_ms_sum': sum(r['actual_trial_wall_ms'] for r in data['trials']),
        'worker_continuous_including_warmup_ms_sum': sum(r['continuous_wall_including_warmup_ms'] for r in data['worker_groups']),
        'worker_warmup_ms_sum': sum(r['warmup_ms'] for r in data['worker_groups']),
        'model_load_seconds_sum': sum(r['model_load_seconds'] for r in data['setups']),
        'history_setup_seconds_sum': sum(r['history_setup_seconds'] for r in data['setups']),
        'scope': '30 request calls,6 sequential GPU workers; model/history setup and warmup are listed separately. Overlapping scopes must not be added as a new wall clock.'}


def report(root=ROOT):
    root = Path(root)
    data = collect(root)
    campaign = _campaign()
    campaign.space(2 << 20)
    out = root/'report'
    out.mkdir(parents=True, exist_ok=True)
    if not data['complete']:
        result = {'passed': False, 'complete': False, 'missing': data['missing'],
                  'sealed_trial_count': data.get('sealed_trial_count', 0), 'at': now()}
        atomic_json(out/'summary.json', result)
        (out/'summary.md').write_text('# 增量输入后台预取与按需LRU\n\n30次正式请求及6组资源释放尚未完成，未发布部分性能均值。\n')
        return result
    proof = campaign.accuracy_evidence()
    with namespace():
        requests, groups, paired = cache.aggregate(data)
    left = {r['request_id']: r for r in requests if r['arm'] == 'incremental'}
    right = {r['request_id']: r for r in requests if r['arm'] == 'demand'}
    for key in ('total_h2d_count', 'total_h2d_bytes', 'prefill_h2d_count',
                'prefill_h2d_bytes', 'decode_h2d_bytes', *COUNT_KEYS):
        delta = [left[rid][key]-right[rid][key] for rid in data['request_ids']]
        paired['incremental_minus_demand'][key] = {'mean': statistics.mean(delta),
                                                   '95ci': cache.metrics.paired_ci(delta)}
    transfer_totals = totals(data)
    wall = whole_campaign(root, data)
    delta = paired['incremental_minus_demand']['actual_trial_wall_ms']
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 30,
        'request_runs_per_method': 15, 'release_groups': 6, 'groups': groups, 'paired': paired,
        'physical_transfer_totals': transfer_totals, 'whole_campaign': wall,
        'accuracy_evidence': proof, 'verified': data['verified'], 'setup_evidence': data['setups'],
        'release_receipts': data['release_receipts'],
        'native_generation_and_routing_equal': True,
        'incremental_predictions_equal_sealed_cpu_reference': True,
        'actual_incremental_d2h_verified': True,
        'faster_than_fair_lru_with_ci': delta['95ci'][1] < 0,
        'count_definition': 'One complete expert H2D record is one copy; two parameter-tensor CUDA copies are not counted as two experts.',
        'mean_scope': 'Average three rounds within each request, then five requests equally. Totals separately sum all15 request runs per method.',
        'timing_scope': 'actual_trial_wall_ms is live.run through actual return including finally cleanup. request_ms/text_ready/tail/decode remain separate. CPU ID-ready includes input transfer, queue and prediction.',
        'd2h_prepare_scope': 'Incremental d2h_outer_prepare_ms uses measured d2h_prepare_wall_ns; the bypassed legacy outer counter is not used. The prepare boundary ends before CPU real-z reconstruction, which remains inside ID-ready and actual request wall.',
        'memory_limit_scope': '13e9 sampled target,256 slots; not instantaneous hard isolation.', 'at': now()}
    helpers._csv(out/'summary.csv', groups)
    helpers._csv(out/'by_request.csv', requests)
    helpers._csv(out/'trials.csv', data['trials'])
    helpers._csv(out/'expert_transfer_totals.csv', transfer_totals)
    helpers._csv(out/'expert_transfer_counts_by_trial.csv', data['transfer_rows'])
    helpers._csv(out/'expert_transfer_counts_by_layer.csv', data['layer_rows'])
    helpers._csv(out/'setup.csv', data['setups'])
    atomic_json(out/'whole_campaign.json', wall)
    lines = ['# 增量输入后台预取与按需LRU：完整请求及专家搬运', '',
        '固定同一5条GSM8K，每方法各3轮，共30次正式请求。各请求先平均三轮，再对5题等权。两方法使用相同256槽、pinned专家及原生模型计算；新预取输入为53向量/Token，真实z在CPU按两次BF16加法重建。', '',
        '| 方法 | 完整调用墙钟ms | 原request_ms | prefill ms | decode ms/Token | 尾排空ms | 每请求prefill搬运 | 每请求decode按需/预取 | 每请求总搬运 | H2D GB/请求 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['request_ms']:.2f} | {row['prefill_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['tail_drain_ms']:.3f} | {row['prefill_h2d_count']:.2f} | {row['decode_demand_copies']:.2f}/{row['decode_prefetch_copies']:.2f} | {row['total_h2d_count']:.2f} | {row['total_h2d_bytes']/1e9:.3f} |")
    lines += ['', f"增量后台预取−按需LRU：完整调用墙钟{delta['mean']:+.2f}ms，2000次请求级配对bootstrap95%区间[{delta['95ci'][0]:+.2f},{delta['95ci'][1]:+.2f}]ms。",
        '本轮支持增量后台预取快于按需LRU。' if result['faster_than_fair_lru_with_ci'] else '本轮未证明增量后台预取快于按需LRU。', '',
        '上表搬运次数为每次完整请求的三轮／五题等权均值，允许小数。下面另列每方法15次真实运行的物理总次数，不与50题准确率回放混合。', '',
        '| 方法：15次运行合计 | prefill按需/预取 | decode按需/预取 | 专家搬运总次数 | 总H2D GB | 不同(层,专家)数 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in transfer_totals:
        lines.append(f"| {LABELS[row['arm']]} | {row['prefill_demand_copies']}/{row['prefill_prefetch_copies']} | {row['decode_demand_copies']}/{row['decode_prefetch_copies']} | {row['total_h2d_count']} | {row['total_h2d_bytes']/1e9:.3f} | {row['total_unique_experts_across_all_runs']} |")
    lines += ['', f"30次正式请求调用墙钟合计{wall['formal_request_call_wall_ms_sum']/1000:.3f}秒；6个worker的连续段（含预热）合计{wall['worker_continuous_including_warmup_ms_sum']/1000:.3f}秒。模型加载合计{wall['model_load_seconds_sum']:.3f}秒，历史及其余setup合计{wall['history_setup_seconds_sum']:.3f}秒；这些边界分别记录，不简单相加冒充整轮墙钟。",
        'whole_campaign.json保存报告时的控制器时钟快照；报告进程退出后，控制器将最终整轮墙钟写入根目录campaign_clock.json与campaign_complete.json。平台等待未单独测量时保留为空，不能用请求耗时之和替代整轮墙钟。', '',
        '搬运次数按一个完整专家计数；一个专家内部两个权重张量的复制不翻倍。按prefill/decode、请求、层分别保存次数、字节和不同专家数。实际原生路由、生成Token与停止原因跨方法／轮次一致；后台预测与封存CPU参考一致。',
        '入口ready/inflight只描述CPU获取时缓存状态，不等同GPU实际停顿。正确预取通常把必要搬运提前，不能把按需次数下降直接写成同等总搬运下降；错误目标预取也不等同永远未被后续Token使用。',
        '增量版D2H准备采用新函数实际测得的d2h_prepare_wall_ns；被绕过的旧outer探针0不算实测。该准备边界止于CPU z重建之前；重建成本仍包含在完整ID-ready及请求墙钟中。',
        'CPU ID-ready、D2H准备、需求获取、H2D事件区间可能重叠，不把分项相加解释端到端差值。13GB为采样目标。此次未重新运行50题准确率，复用此前80,000事件逐位等价收据。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'summary.json', result)
    outputs = ('summary.md', 'summary.json', 'summary.csv', 'by_request.csv', 'trials.csv',
               'expert_transfer_totals.csv', 'expert_transfer_counts_by_trial.csv',
               'expert_transfer_counts_by_layer.csv', 'setup.csv', 'whole_campaign.json')
    atomic_json(out/'publication.json', {'passed': True, 'identity': data['identity'],
        'outputs': {name: sha_file(out/name) for name in outputs}, 'at': now()})
    return result
