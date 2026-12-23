"""CPU-only recovery of v7 reporting; sealed GPU measurements stay untouched."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import statistics

from .common import BusinessBusy, atomic_json, now, read_json, sha_file
from . import cpu_traffic_iteration as campaign
from . import cpu_traffic_report as frozen

LEGACY_KEYS = tuple(key for key in frozen.TRAFFIC_KEYS if key.startswith('legacy_'))
PHYSICAL_KEYS = tuple(key for key in frozen.TRAFFIC_KEYS if not key.startswith('legacy_'))


def binding():
    config = read_json(campaign.ROOT/'run_config.json')
    for name, expected in config['sources'].items():
        if sha_file(campaign.campaign.source_path(name)) != expected:
            raise ValueError('Frozen original source changed: '+name)
    return {'original_identity': config['identity'], 'originals_sha256': config['sources'],
            'config_sha256': sha_file(campaign.ROOT/'run_config.json'),
            'recovery_source_sha256': sha_file(__file__)}


def traffic(detail, row):
    actual = {}
    for event in detail['demand_events']:
        if event['phase'] == 'decode':
            actual.setdefault((event['step'], event['layer']), set()).add(event['expert'])
    starts = {(event['step'], event['target'], int(expert))
              for event in detail['gate_events'] for expert, action in event['actions'].items()
              if action == 'started'}
    physical = sum(event['kind'] == 'prefetch' for event in detail['transfers'])
    if len(starts) != physical:
        raise ValueError('Started/physical prefetch count differs')
    # finish updated cache.stats after cache_stats had already been copied.
    # Legacy lifetime fields therefore were never captured in trial.json.
    return {**{key: None for key in LEGACY_KEYS},
            'prefetch_physical_copies': physical,
            'prefetch_wrong_for_target': sum(expert not in actual.get((step, layer), set())
                                             for step, layer, expert in starts),
            'prefetch_cold_insertions': row['cache_stats'].get('prefetch_cold_insertions', 0)}


def collect(root):
    previous = frozen.traffic
    frozen.traffic = traffic
    try: return frozen.collect(root)
    finally: frozen.traffic = previous


def aggregate(data):
    cache = frozen.cache
    old = cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS
    cache.ARMS, cache.MODES, cache.COMPARISONS = campaign.ARMS, campaign.MODES, campaign.COMPARISONS
    cache.MEAN_KEYS = (*old[3], *PHYSICAL_KEYS)
    try: requests, groups, paired = cache.aggregate(data)
    finally: cache.ARMS, cache.MODES, cache.COMPARISONS, cache.MEAN_KEYS = old
    for row in (*requests, *groups): row.update({key: None for key in LEGACY_KEYS})
    for left, right in campaign.COMPARISONS:
        lhs = {r['request_id']: r for r in requests if r['arm'] == left}
        rhs = {r['request_id']: r for r in requests if r['arm'] == right}
        for key in ('total_h2d_bytes', 'decode_h2d_bytes', *PHYSICAL_KEYS):
            differences = [lhs[rid][key]-rhs[rid][key] for rid in data['request_ids']]
            paired[left+'_minus_'+right][key] = {'mean': statistics.mean(differences),
                                                '95ci': cache.metrics.paired_ci(differences)}
        paired[left+'_minus_'+right].update({key: None for key in LEGACY_KEYS})
    return requests, groups, paired


def report():
    before = binding(); data = collect(campaign.ROOT)
    requests, groups, paired = aggregate(data)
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
        'recovery': before, 'missing_metrics': {key: 'Not captured: cache_stats snapshot preceded finish accounting; no GPU rerun.' for key in LEGACY_KEYS},
        'quality_scope': 'Reuses old verified50/80000 CPU replay; this round verifies real smoke and native/prediction equality.',
        'memory_scope': 'No new GPU/pinned/history tensor payload. Actual CPU RSS/PSS and GPU allocation/peaks reported separately.',
        'at': now()}
    if before != binding(): raise ValueError('Original or recovery source changed during read-only report')
    campaign.space(2 << 20); out = campaign.ROOT/'report'; out.mkdir(parents=True, exist_ok=True)
    frozen.helpers._csv(out/'summary.csv', groups); frozen.helpers._csv(out/'by_request.csv', requests)
    lines = ['# 预取保留受害槽年龄：真实请求与搬运对照', '',
        '固定5题各3轮，共45次正式请求、9组释放；现有原始输出全部只读核验，未重跑GPU。',
        '候选仅改变已占用槽预取替换后的年龄；初始空槽填充、预测数学及真实路由不变。', '',
        '| 方法 | 完整请求ms | decode ms/Token | 全请求H2D GB | decode按需/预取 | 错误目标预取 | CPU ID mean/P95 ms | CPU RSS/PSS GiB | GPU采样峰值GB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        prediction = '不运行' if row['id_ready_ms_event_mean'] is None else f"{row['id_ready_ms_event_mean']:.3f}/{row['id_ready_ms_p95']:.3f}"
        lines.append(f"| {campaign.LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['total_h2d_bytes']/1e9:.3f} | {row['decode_demand_copies']:.1f}/{row['decode_prefetch_copies']:.1f} | {row['prefetch_wrong_for_target']:.1f} | {prediction} | {row['cpu_rss_bytes']/(1<<30):.3f}/{row['cpu_pss_bytes']/(1<<30):.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
    for left, right in campaign.COMPARISONS:
        delta = paired[left+'_minus_'+right]['actual_trial_wall_ms']
        lines += ['', f"{campaign.LABELS[left]}−{campaign.LABELS[right]}：{delta['mean']:+.2f}ms，2000次请求配对95%区间[{delta['95ci'][0]:+.2f},{delta['95ci'][1]:+.2f}]ms。"]
    lines += ['', '候选相对原后台支持本轮提速。' if result['candidate_faster_than_reference_with_ci'] else '候选相对原后台尚无可靠提速证据，保留原后台。',
        '候选相对已选LRU支持本轮提速。' if result['candidate_faster_than_best_lru_with_ci'] else '尚未证明候选快于已选LRU。', '',
        'legacy生命周期统计未实际保存：cache_stats快照早于finish更新，统一标未测（JSON null／CSV空白），不填零。旧origin marker还有slot局部generation碰撞限制。',
        '物理搬运按transfers核算；错误目标预取按started与该Token目标层的真实需求比较，该权重仍可能用于后续Token，不能全部称为浪费。',
        'CPU-ready、维护和尾排空保留原边界；需求获取墙钟不等于GPU等待，H2D事件括号不等于纯DMA时间。13GB为采样目标。旧50题准确率不是本轮新测。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); atomic_json(out/'summary.json', result)
    return result


def run():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    proof = binding()
    snapshot = campaign.EXECUTION/'recovery_source'; snapshot.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, snapshot/Path(__file__).name)
    atomic_json(snapshot/'binding.json', proof)
    with campaign.scope(), campaign.campaign.namespace() as base, base.guarded() as guard, \
            guard.GammaBudgetMonitor(output=campaign.ROOT, execution=campaign.EXECUTION) as monitor:
        configure(monitor, campaign.ROOT, MODEL)
        while True:
            try:
                attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=', 'python3', '-m',
                    'moe_am.cpu_traffic_report_recovery', 'worker'], label='cpu-traffic-report-recovery')
                break
            except BusinessBusy: monitor.rearm()
    summary = campaign.ROOT/'report/summary.json'
    if proof != binding() or not read_json(summary).get('complete'):
        raise ValueError('Recovery publication validation failed')
    atomic_json(campaign.ROOT/'report/publication.json', {'passed': True, 'attempt': str(attempt),
                'summary_sha256': sha_file(summary), 'recovery': proof, 'at': now()})
    with campaign.scope(): campaign.campaign.status('complete', automatic_resume=False, report_recovered=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('run', 'worker'))
    args = parser.parse_args()
    run() if args.command == 'run' else report()
