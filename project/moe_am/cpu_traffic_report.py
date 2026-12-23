"""Read-only same-round traffic and real request report; never launches work."""
from contextlib import contextmanager
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, now, read_json, sha_file
from . import cpu_cache_report as cache
from . import cpu_specialized_report as three
from . import cpu_overlap_report as helpers
from . import cpu_traffic_iteration as campaign

TRAFFIC_KEYS = ('legacy_origin_markers', 'legacy_used_origin_markers',
                'legacy_eviction_before_use_records', 'legacy_unobserved_origin_markers',
                'prefetch_physical_copies', 'prefetch_wrong_for_target',
                'legacy_intended_ready_accesses', 'legacy_intended_inflight_accesses',
                'prefetch_cold_insertions')


@contextmanager
def namespace():
    values = {'ARMS': campaign.ARMS, 'MODES': campaign.MODES,
              'COMPARISONS': campaign.COMPARISONS,
              'MEAN_KEYS': (*cache.MEAN_KEYS, *TRAFFIC_KEYS)}
    previous = {key: getattr(cache, key) for key in values}
    for key, value in values.items(): setattr(cache, key, value)
    try: yield
    finally:
        for key, value in previous.items(): setattr(cache, key, value)


def traffic(detail, row):
    """Distinguish wrong-at-target, unused-before-eviction and lifetime use."""
    demands = detail['demand_events']
    actual, used, ready, inflight = {}, set(), 0, 0
    for event in demands:
        if event['phase'] != 'decode': continue
        actual.setdefault((event['step'], event['layer']), set()).add(event['expert'])
        origin = event.get('prefetch_origin')
        if origin is not None:
            marker = origin[0], origin[1], event['expert']
            used.add(marker)
            if origin[:2] == [event['step'], event['layer']] or tuple(origin[:2]) == (event['step'], event['layer']):
                ready += event['state_before_acquire'] == 'ready'
                inflight += event['state_before_acquire'] == 'inflight'
    starts = set()
    for event in detail['gate_events']:
        for expert, action in event['actions'].items():
            if action == 'started': starts.add((event['step'], event['target'], int(expert)))
    physical = sum(t['kind'] == 'prefetch' for t in detail['transfers'])
    if len(starts) != physical:
        raise ValueError('Prefetch origin/physical-copy accounting differs')
    stats = row['cache_stats']
    if row['mode'] == 'background':
        count, nused, evicted = (stats.get(key) for key in TRAFFIC_KEYS[:3])
        if (any(type(value) is not int or value < 0 for value in (count, nused, evicted))
                or nused > count):
            raise ValueError('Joined prefetch lifetime accounting is missing or inconsistent')
        # Actual origin was captured before acquire; a racing initial submit may
        # be recognized by the arbiter only after that capture. Keep both scopes.
    else: count = nused = evicted = 0
    return dict(legacy_origin_markers=count, legacy_used_origin_markers=nused,
        legacy_eviction_before_use_records=evicted, legacy_unobserved_origin_markers=count-nused,
        prefetch_physical_copies=physical,
        prefetch_wrong_for_target=sum(expert not in actual.get((step, layer), set())
                                      for step, layer, expert in starts),
        legacy_intended_ready_accesses=ready, legacy_intended_inflight_accesses=inflight,
        prefetch_cold_insertions=stats.get('prefetch_cold_insertions', 0))


def collect(root):
    root = Path(root)
    config = read_json(root/'run_config.json')
    if config['mode_by_arm'] != campaign.MODES:
        raise ValueError('Frozen arm modes changed')
    data = three.collect(root)
    if not data['complete']: raise ValueError('All45 trials and9 releases required')
    setups, releases, containers = [], [], set()
    for arm in campaign.ARMS:
        for rnd in range(3):
            base = root/arm/'timing'/campaign.mode_for(arm)/str(rnd)
            seal = base/'release_complete.json'; release = read_json(seal)
            outer = read_json(Path(release['attempt'])/'complete.json')
            if outer['container_id'] in containers: raise ValueError('Worker container reused between groups')
            containers.add(outer['container_id'])
            setup = base/'setup.json'
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup), 'sha256': sha_file(setup),
                           'allocation': read_json(setup)['allocation']})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
    for row in data['trials']:
        wall = row.get('actual_trial_wall_ms')
        if isinstance(wall, bool) or not isinstance(wall, (float, int)) or not math.isfinite(wall) or wall < row['request_ms']:
            raise ValueError('Actual function-return wall is missing or invalid')
        campaign.previous.checked_native_counts('specialized', row['decode_steps'], row.get('native_expert_stats'))
        path = root/row['arm']/'timing'/row['mode']/str(row['round'])/row['request_id'].replace(':', '_')/'events.json.gz'
        with gzip.open(path, 'rt') as stream: detail = json.load(stream)
        campaign.checked_path(row['arm'], {**row, 'transfers': detail['transfers']})
        row.update(**helpers._d2h(row), **traffic(detail, row))
    data.update(setups=setups, release_receipts=releases)
    return data


def report(root=campaign.ROOT):
    root = Path(root); data = collect(root)
    with namespace(): requests, groups, paired = cache.aggregate(data)
    # Also pair physical bytes and the new traffic classifications by request.
    for left, right in campaign.COMPARISONS:
        lhs = {r['request_id']: r for r in requests if r['arm'] == left}
        rhs = {r['request_id']: r for r in requests if r['arm'] == right}
        for key in ('total_h2d_bytes', 'decode_h2d_bytes', *TRAFFIC_KEYS):
            differences = [lhs[rid][key]-rhs[rid][key] for rid in data['request_ids']]
            paired[left+'_minus_'+right][key] = {'mean': statistics.mean(differences),
                                                '95ci': cache.metrics.paired_ci(differences)}
    primary = paired['specialized_minus_reference']['actual_trial_wall_ms']
    fair = paired['specialized_minus_demand']['actual_trial_wall_ms']
    result = {'passed': True, 'complete': True, 'identity': data['identity'],
        'config_sha256': data['config_sha256'], 'requests': 5, 'rounds': 3, 'trials': 45,
        'release_groups': 9, 'groups': groups, 'paired': paired, 'verified': data['verified'],
        'setup_evidence': data['setups'], 'release_receipts': data['release_receipts'],
        'native_generation_and_routing_equal': True, 'cpu_prediction_candidate_fallback_and_ids_equal': True,
        'native_expert_coverage_verified': True, 'primary_latency': 'actual_trial_wall_ms',
        'candidate_faster_than_reference_with_ci': primary['95ci'][1] < 0,
        'candidate_faster_than_best_lru_with_ci': fair['95ci'][1] < 0,
        'quality_scope': 'Reuses old verified50/80000 CPU replay because predictor mathematics unchanged; this round verifies real smoke and live prediction/native equality.',
        'memory_scope': 'No new GPU/pinned/history tensor payload; actual CPU RSS/PSS, GPU allocation and peak measured. Scalar metadata is not zero storage.',
        'at': now()}
    campaign.space(2 << 20); out = root/'report'; out.mkdir(parents=True, exist_ok=True)
    helpers._csv(out/'summary.csv', groups); helpers._csv(out/'by_request.csv', requests)
    lines = ['# 预取插入年龄：真实请求与搬运对照', '',
        '固定5题各3轮，共45次正式请求和9组释放；先请求内平均三轮，再请求等权。',
        '候选只改变已占用槽被预取替换后的年龄：保留受害槽年龄，真实需求命中后再晋升。初始空槽填充不变；这与标准LRU插入政策不同。', '',
        '| 方法 | 完整请求ms | decode ms/Token | 全请求H2D GB | decode按需/预取 | 旧归因未用驱逐记录 | CPU RSS/PSS GiB | GPU采样峰值GB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        lines.append(f"| {campaign.LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['total_h2d_bytes']/1e9:.3f} | {row['decode_demand_copies']:.1f}/{row['decode_prefetch_copies']:.1f} | {row['legacy_eviction_before_use_records']:.1f} | {row['cpu_rss_bytes']/(1<<30):.3f}/{row['cpu_pss_bytes']/(1<<30):.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
    for left, right in campaign.COMPARISONS:
        delta = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines += ['', f"{campaign.LABELS[left]}−{campaign.LABELS[right]}：{delta['mean']:+.2f}ms，2000次请求配对95%区间[{delta['95ci'][0]:+.2f},{delta['95ci'][1]:+.2f}]ms。"]
    lines += ['', '候选相对原后台的区间上界低于0，支持本轮提速。' if result['candidate_faster_than_reference_with_ci'] else '候选相对原后台尚无可靠提速证据，保留原后台。',
        '候选相对已选LRU的区间上界低于0。' if result['candidate_faster_than_best_lru_with_ci'] else '本轮尚未证明候选快于已选LRU。', '',
        '物理搬运与目标错误预取按transfers和实际目标需求计数；错误目标权重仍可能被后续Token使用，额外字节不全部等于可删除浪费。',
        'legacy字段仅作旧归因诊断：slot局部generation跨槽可能碰撞，不能作为精确未用搬运或驱逐计数。诊断在arbiter停止后汇总，不新增逐事件热路径监控。需求获取墙钟不是GPU实际等待；H2D事件括号不是纯DMA时间，不把重叠分项直接相加。',
        '完整请求终点包含必要排空及本地收尾。CPU-ready保持CPU实际收到ID；各组13GB为采样目标。预测质量沿用已有独立验证，不声称本轮重新评估全部50题。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    return result
