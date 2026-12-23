"""Read-only CPU lookahead report, with method-specific prediction equality."""
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_twoahead_iteration as campaign
from . import cpu_cache_report as cache
from . import cpu_overlap_report as helpers

FLOW_KEYS = ('decode_ready_acquires', 'decode_inflight_acquires', 'decode_missing_acquires',
             'prefetch_wrong_for_target', 'prefetch_physical_copies',
             'prefetch_correct_ready', 'prefetch_correct_inflight', 'prefetch_correct_missing')


def flow(detail):
    demands = [r for r in detail['demand_events'] if r['phase'] == 'decode']
    actual = {}
    for row in demands:
        key = row['step'], row['layer'], row['expert']
        if key in actual: raise ValueError('Duplicate native decode expert demand')
        if row['state_before_acquire'] not in ('ready', 'inflight', 'missing'):
            raise ValueError('Unknown actual demand entry state')
        actual[key] = row['state_before_acquire']
    started = {(r['step'], r['target'], int(expert)) for r in detail['gate_events']
               for expert, action in r['actions'].items() if action == 'started'}
    physical = sum(r['kind'] == 'prefetch' for r in detail['transfers'])
    if len(started) != physical: raise ValueError('Physical prefetch/start accounting differs')
    return {'decode_'+state+'_acquires': sum(r['state_before_acquire'] == state for r in demands)
            for state in ('ready', 'inflight', 'missing')} | {
        'prefetch_wrong_for_target': sum(key not in actual for key in started),
        'prefetch_physical_copies': physical,
        **{'prefetch_correct_'+state: sum(actual.get(key) == state for key in started)
           for state in ('ready', 'inflight', 'missing')}}


def collect(root=campaign.ROOT):
    root = Path(root); config = read_json(root/'run_config.json')
    if config['mode_by_arm'] != campaign.MODES: raise ValueError('Frozen arm mode map differs')
    expected_ids = cache.metrics._expected_ids()
    trials, samples, verified, releases, setups, signatures, containers = [], [], [], [], [], {}, set()
    for arm in campaign.ARMS:
        mode = campaign.mode_for(arm)
        for rnd in range(3):
            base = root/arm/'timing'/mode/str(rnd); seal = base/'release_complete.json'
            release = read_json(seal); group_path = base/'complete.json'; group = read_json(group_path)
            identity = digest({'identity': config['identity'], 'arm': arm, 'stage': 'timing', 'mode': mode, 'round': rnd})
            if (not release.get('passed') or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(group_path) or not group.get('passed')
                    or group.get('identity') != identity or not group.get('resources_closed')
                    or group.get('requests') != 5 or group.get('round') != rnd or group.get('mode') != mode):
                raise ValueError('Formal group/release identity differs')
            attempt = Path(release['attempt']); outer = read_json(attempt/'complete.json'); freed = read_json(attempt/'release.json')
            if (not outer.get('passed') or outer.get('exit_code') != 0 or not freed.get('released')
                    or not freed.get('gpu_release', {}).get('verified') or not outer.get('container_id')
                    or outer['container_id'] != freed.get('container_id') or outer['container_id'] in containers):
                raise ValueError('Owned container exit/release differs')
            containers.add(outer['container_id']); setup_path = base/'setup.json'; setup = read_json(setup_path)
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup_path), 'sha256': sha_file(setup_path),
                           'allocation': setup['allocation']})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
            markers = sorted(base.glob('*/complete.json')); ids = []
            if len(markers) != 5: raise ValueError('Exactly5 formal requests per group required')
            for marker in markers:
                row, sample, proof = cache.metrics._load_trial(marker, setup, identity, mode, rnd)
                if row.get('execution_arm') != arm: raise ValueError('Recorded arm differs')
                wall = row.get('actual_trial_wall_ms')
                if isinstance(wall, bool) or not isinstance(wall, (float, int)) or not math.isfinite(wall) or wall < row['request_ms']:
                    raise ValueError('Actual function-return wall missing/invalid')
                campaign.previous.checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
                event_path = marker.parent/'events.json.gz'
                signature = helpers._prediction_signature(event_path, row['decode_steps'], mode)
                if mode == 'background':
                    key = arm, row['request_id']
                    if key in signatures and signatures[key] != signature:
                        raise ValueError('Same method changed predictions between repetitions')
                    signatures[key] = signature
                with gzip.open(event_path, 'rt') as stream: detail = json.load(stream)
                if arm == 'specialized':
                    for event in detail['prediction_events']:
                        layer = event['layer']; expected = 1 if layer == 2 else 2
                        if event.get('distance') != expected or event.get('source_layer') != layer-expected:
                            raise ValueError('Actual two-layer delivery source differs')
                if arm == 'demand':
                    if any(r.get('completion_event_count') != 2 for r in detail['transfers']):
                        raise ValueError('Selected LRU completion path missing')
                elif any('completion_event_count' in r for r in detail['transfers']):
                    raise ValueError('CPU arm unexpectedly changed transfer completion')
                row.update(arm=arm, **helpers._d2h(row), **flow(detail))
                trials.append(row); samples.append({'arm': arm, 'request_id': row['request_id'], 'round': rnd, **sample})
                verified.append({'arm': arm, **proof}); ids.append(row['request_id'])
            if tuple(sorted(ids)) != expected_ids: raise ValueError('Frozen5-request set differs')
    if len(trials) != 45 or len(releases) != 9: raise ValueError('All45 formal/9 releases required')
    for rid in expected_ids:
        part = [r for r in trials if r['request_id'] == rid]
        for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(r[key] != part[0][key] for r in part[1:]): raise ValueError('Native result changed across arms/repetitions')
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
            'request_ids': expected_ids, 'identity': config['identity'], 'config_sha256': sha_file(root/'run_config.json'),
            'setups': setups, 'release_receipts': releases}


@contextmanager
def namespace():
    old = cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS
    cache.ARMS, cache.MODES, cache.COMPARISONS = campaign.ARMS, campaign.MODES, campaign.COMPARISONS
    cache.MEAN_KEYS = (*old[3], *FLOW_KEYS)
    try: yield
    finally: cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS = old


def report(root=campaign.ROOT):
    root = Path(root); data = collect(root); accuracy_proof = campaign.accuracy_evidence()
    accuracy = read_json(root/'accuracy/summary.json')
    with namespace(): requests, groups, paired = cache.aggregate(data)
    for row in requests:
        correct = sum(row['prefetch_correct_'+state] for state in ('ready', 'inflight', 'missing'))
        row['prefetch_correct_entry_ready_fraction'] = row['prefetch_correct_ready']/correct if correct else None
    for row in groups:
        fractions = [r['prefetch_correct_entry_ready_fraction'] for r in requests if r['arm'] == row['arm']]
        row['prefetch_correct_entry_ready_fraction'] = statistics.mean(fractions) if all(v is not None for v in fractions) else None
    for left, right in campaign.COMPARISONS:
        lhs = {r['request_id']: r for r in requests if r['arm'] == left}
        rhs = {r['request_id']: r for r in requests if r['arm'] == right}
        for key in ('total_h2d_bytes', 'decode_h2d_bytes', *FLOW_KEYS):
            delta = [lhs[rid][key]-rhs[rid][key] for rid in data['request_ids']]
            paired[left+'_minus_'+right][key] = {'mean': statistics.mean(delta), '95ci': cache.metrics.paired_ci(delta)}
    primary = paired['specialized_minus_reference']['actual_trial_wall_ms']
    fair = paired['specialized_minus_demand']['actual_trial_wall_ms']
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 45,
        'release_groups': 9, 'groups': groups, 'paired': paired, 'verified': data['verified'],
        'setup_evidence': data['setups'], 'release_receipts': data['release_receipts'],
        'accuracy_evidence': accuracy_proof, 'accuracy': accuracy['results'],
        'native_generation_and_routing_equal': True, 'same_method_prediction_equality': True,
        'native_expert_coverage_verified': True, 'primary_latency': 'actual_trial_wall_ms',
        'twoahead_faster_than_oneahead_with_ci': primary['95ci'][1] < 0,
        'twoahead_faster_than_lru_with_ci': fair['95ci'][1] < 0,
        'quality_scope': 'New CPU two-layer80k serial/actual-actor panel; old one-layer baseline is read-only reused. Main targets3..26 and boundary2 are separate.',
        'at': now()}
    campaign.space(2 << 20); out = root/'report'; out.mkdir(parents=True, exist_ok=True)
    helpers._csv(out/'summary.csv', groups); helpers._csv(out/'by_request.csv', requests)
    main = accuracy['results']['main_twoahead_3_26']
    lines = ['# CPU提前两层预测预取：同轮对照', '',
        '提前两层使用真实source状态做一次局部配对，再用估计分支做下一层配对；每个目标仅交付一次。目标2保留提前一层边界，目标3–26提前两层。',
        '准确率50题/80,000事件；主集排除首decode。性能固定5题各3轮，45次正式请求、9组释放。', '',
        '| 方法 | 主集3–26 Recall@6 | 完整命中 | 完整请求ms | decode ms/Token | H2D GB | decode按需/预取 | 正确预取入口ready | ID mean/P95 ms | GPU采样峰值GB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        if row['arm'] == 'demand': quality = '不预测 | 不预测'; prediction = '不运行'
        else:
            prefix = 'oneahead' if row['arm'] == 'reference' else 'twoahead'
            quality = f"{100*main[prefix+'_recall']:.3f}% | {100*main[prefix+'_exact']:.3f}%"
            prediction = f"{row['id_ready_ms_event_mean']:.3f}/{row['id_ready_ms_p95']:.3f}"
        ready = '不适用' if row['prefetch_correct_entry_ready_fraction'] is None else f"{100*row['prefetch_correct_entry_ready_fraction']:.2f}%"
        lines.append(f"| {campaign.LABELS[row['arm']]} | {quality} | {row['actual_trial_wall_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['total_h2d_bytes']/1e9:.3f} | {row['decode_demand_copies']:.1f}/{row['decode_prefetch_copies']:.1f} | {ready} | {prediction} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
    for left, right in campaign.COMPARISONS:
        delta = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines += ['', f"{campaign.LABELS[left]}−{campaign.LABELS[right]}：{delta['mean']:+.2f}ms，2000次请求配对95%区间[{delta['95ci'][0]:+.2f},{delta['95ci'][1]:+.2f}]ms。"]
    lines += ['', '提前两层相对提前一层支持本轮提速。' if result['twoahead_faster_than_oneahead_with_ci'] else '尚未证明提前两层快于提前一层。',
        '提前两层相对LRU支持本轮提速。' if result['twoahead_faster_than_lru_with_ci'] else '尚未证明提前两层快于LRU。', '',
        'CSV保存CPU RSS/PSS、GPU allocated/reserved和峰值、D2H和CPU需求获取；CPU-ready、维护与尾排空保留。需求获取墙钟不等于GPU等待，H2D事件括号不等于纯DMA时间，不直接累加重叠分项。',
        '正确预取按唯一(step,target,expert)把实际started与原生需求入口状态连接，分ready/inflight/missing，三者加错误目标数等于实际预取数；ready比例先请求内计数再请求等权。inflight只是入口观察到尚在搬运，不能直接视为GPU stall。',
        '错误目标预取可能被后续Token使用，不能全部当作浪费。未保存的legacy origin诊断不恢复、不补零。13GB为采样目标。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    return result
