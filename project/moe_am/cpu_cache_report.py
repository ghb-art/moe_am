"""Read-only four-arm cache-cost report with a fair optimized-LRU control.

Only this campaign's complete60 trials/12 release seals are accepted. Native
mode comes from the frozen mode_by_arm map, including demand_opt=demand.
The outer actual_trial_wall_ms and the older request_ms remain distinct.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_fast_report as metrics
from . import cpu_overlap_report as helpers

ROOT = Path('/opt/moe/data/results/deepseek_cpu_cache_v3')
ARMS = ('demand', 'reference', 'demand_opt', 'specialized')
LABELS = {'demand': '原LRU按需', 'reference': '上一轮后台版',
          'demand_opt': '同缓存优化LRU', 'specialized': '同缓存优化后台预测'}
MODES = {'demand': 'demand', 'reference': 'background',
         'demand_opt': 'demand', 'specialized': 'background'}
MEAN_KEYS = (*metrics.MEAN_KEYS, 'actual_trial_wall_ms')
OPTIONAL_KEYS = helpers.OPTIONAL_KEYS
COMPARISONS = (('specialized', 'reference'), ('demand_opt', 'demand'),
               ('specialized', 'demand_opt'), ('specialized', 'demand'))


def collect(root=ROOT):
    root = Path(root)
    config_path = root / 'run_config.json'
    if not config_path.exists():
        return {'complete': False, 'missing': ['run_config.json'], 'trials': []}
    config = read_json(config_path)
    mode_by_arm = config.get('mode_by_arm')
    if mode_by_arm != MODES:
        raise ValueError('Frozen mode_by_arm must explicitly identify both demand controls')
    expected_ids = metrics._expected_ids()
    missing, trials, samples, verified, signatures, setups, releases = [], [], [], [], {}, [], []
    attempts, containers = set(), set()
    for arm in ARMS:
        mode = mode_by_arm[arm]
        for rnd in range(3):
            base = root / arm / 'timing' / mode / str(rnd)
            seal = base / 'release_complete.json'
            if not seal.exists():
                missing.append(str(seal.relative_to(root)))
                continue
            identity = digest({'identity': config['identity'], 'arm': arm,
                               'stage': 'timing', 'mode': mode, 'round': rnd})
            release, group = read_json(seal), read_json(base / 'complete.json')
            if (release.get('passed') is not True or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(base / 'complete.json')
                    or group.get('passed') is not True or group.get('identity') != identity
                    or group.get('resources_closed') is not True or group.get('stage') != 'timing'
                    or group.get('mode') != mode or group.get('round') != rnd or group.get('requests') != 5):
                raise ValueError('Timing completion or release seal differs: ' + str(base))
            attempt = Path(release['attempt'])
            outer, released = read_json(attempt / 'complete.json'), read_json(attempt / 'release.json')
            if (outer.get('passed') is not True or outer.get('exit_code') != 0
                    or released.get('released') is not True
                    or released.get('gpu_release', {}).get('verified') is not True
                    or not outer.get('container_id') or outer['container_id'] != released.get('container_id')):
                raise ValueError('Actual container exit or owned GPU release differs')
            if str(attempt) in attempts or outer['container_id'] in containers:
                raise ValueError('Distinct timing groups must have distinct owned worker attempts')
            attempts.add(str(attempt)); containers.add(outer['container_id'])
            setup_path = base / 'setup.json'
            setup = read_json(setup_path)
            # Preserve actual metadata inventory without guessing missing bytes.
            metadata = {key: value for key, value in setup.items()
                        if any(word in key.lower() for word in ('metadata', 'ordered', 'fence', 'pool'))}
            setups.append({'arm': arm, 'round': rnd, 'path': str(setup_path),
                           'sha256': sha_file(setup_path), 'allocation': setup['allocation'],
                           'cpu_metadata_observation': metadata or None})
            releases.append({'arm': arm, 'round': rnd, 'path': str(seal), 'sha256': sha_file(seal)})
            markers = sorted(base.glob('*/complete.json'))
            if len(markers) != 5:
                raise ValueError('A sealed group requires exactly five trials')
            group_ids = []
            for marker in markers:
                row, sample, receipt = metrics._load_trial(marker, setup, identity, mode, rnd)
                if row.get('execution_arm') != arm:
                    raise ValueError('Execution arm differs from its result namespace')
                wall = row.get('actual_trial_wall_ms')
                if (isinstance(wall, bool) or not isinstance(wall, (int, float))
                        or not math.isfinite(wall) or wall < row['request_ms']):
                    raise ValueError('Measured actual_trial_wall_ms is missing, invalid, or shorter than request_ms')
                signature = helpers._prediction_signature(marker.parent / 'events.json.gz', row['decode_steps'], mode)
                if mode == 'background':
                    rid = row['request_id']
                    if rid in signatures and signatures[rid] != signature:
                        raise ValueError('Background candidate/fallback/Top6 results differ')
                    signatures[rid] = signature
                row.update(arm=arm, **helpers._d2h(row))
                trials.append(row)
                samples.append({'arm': arm, 'request_id': row['request_id'], 'round': rnd, **sample})
                verified.append({'arm': arm, **receipt})
                group_ids.append(row['request_id'])
            if tuple(sorted(group_ids)) != expected_ids:
                raise ValueError('Frozen five-request set differs')
    if missing:
        return {'complete': False, 'missing': missing, 'sealed_trial_count': len(trials), 'trials': []}
    if len(trials) != 60 or len(releases) != 12:
        raise ValueError('Exactly60 trials and12 owned-release seals required')
    for rid in expected_ids:
        rows = [row for row in trials if row['request_id'] == rid]
        for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(row[key] != rows[0][key] for row in rows[1:]):
                raise ValueError('Arms or repetitions changed native ' + key)
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
            'request_ids': expected_ids, 'identity': config['identity'], 'config_sha256': sha_file(config_path),
            'mode_by_arm': mode_by_arm, 'setups': setups, 'release_receipts': releases,
            'cpu_metadata_definition': (config['cpu_metadata_definition'] if 'cpu_metadata_definition' in config
                else config.get('parent_evidence', {}).get('cpu_metadata_definition'))}


def aggregate(data):
    by_request, groups = [], []
    for arm in ARMS:
        for rid in data['request_ids']:
            rows = [row for row in data['trials'] if row['arm'] == arm and row['request_id'] == rid]
            if len(rows) != 3 or {row['round'] for row in rows} != {0, 1, 2}:
                raise ValueError('Three distinct repetitions per request required')
            by_request.append({'arm': arm, 'request_id': rid,
                **{key: statistics.mean(row[key] for row in rows) for key in MEAN_KEYS},
                **{key: max(row[key] for row in rows) for key in metrics.PEAK_KEYS},
                **{key: helpers._optional_mean(rows, key) for key in OPTIONAL_KEYS},
                'late_fraction': helpers._optional_mean(rows, 'late_fraction')})
        rows = [row for row in by_request if row['arm'] == arm]
        group = {'arm': arm,
            **{key: statistics.mean(row[key] for row in rows) for key in MEAN_KEYS},
            **{key: max(row[key] for row in rows) for key in metrics.PEAK_KEYS},
            **{key: helpers._optional_mean(rows, key) for key in OPTIONAL_KEYS},
            'late_fraction': helpers._optional_mean(rows, 'late_fraction')}
        for metric in ('id_ready_ms', 'worker_ms', 'queue_ms'):
            values = [value for sample in data['samples'] if sample['arm'] == arm for value in sample[metric]]
            group[metric + '_event_mean'] = statistics.mean(values) if values else None
            for label, fraction in (('p50', .5), ('p95', .95), ('p99', .99)):
                group[metric + '_' + label] = metrics._percentile(values, fraction)
        groups.append(group)
    paired = {}
    for left_arm, right_arm in COMPARISONS:
        left = {row['request_id']: row for row in by_request if row['arm'] == left_arm}
        right = {row['request_id']: row for row in by_request if row['arm'] == right_arm}
        comparison = {}
        for key in ('actual_trial_wall_ms', 'request_ms', 'decode_ms_token', 'prefill_ms',
                    'text_ready_ms', 'tail_drain_ms', 'decode_h2d_count', 'decode_demand_copies',
                    'decode_prefetch_copies', 'decode_h2d_stream_ms', 'decode_acquire_ms_token', *OPTIONAL_KEYS):
            if any(left[rid][key] is None or right[rid][key] is None for rid in data['request_ids']):
                comparison[key] = None
                continue
            differences = [left[rid][key] - right[rid][key] for rid in data['request_ids']]
            comparison[key] = {'mean': statistics.mean(differences), '95ci': metrics.paired_ci(differences)}
        paired[left_arm + '_minus_' + right_arm] = comparison
    return by_request, groups, paired


def report(root=ROOT):
    root = Path(root)
    data = collect(root)
    out = root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    result = {'passed': False, 'complete': False, 'at': now(), 'source_sha256': sha_file(__file__),
              'metric_helper_sha256': sha_file(metrics.__file__), 'overlap_helper_sha256': sha_file(helpers.__file__)}
    if not data['complete']:
        result.update(status='incomplete', missing=data['missing'], sealed_trial_count=data.get('sealed_trial_count', 0))
        text = '# CPU专家缓存执行对照\n\n60次正式请求和12组释放尚未齐全，未发布部分均值。\n'
    else:
        by_request, groups, paired = aggregate(data)
        primary = paired['specialized_minus_demand_opt']['actual_trial_wall_ms']
        result.update(passed=True, complete=True, status='measured', trials=60, release_groups=12,
            requests=5, rounds=3, identity=data['identity'], config_sha256=data['config_sha256'],
            mode_by_arm=data['mode_by_arm'], groups=groups, paired=paired, verified=data['verified'],
            setup_evidence=data['setups'], release_receipts=data['release_receipts'],
            cpu_metadata_definition=data['cpu_metadata_definition'],
            cpu_metadata_definition_scope='Configured logical definition, not an actual allocation/RSS measurement',
            native_generation_and_routing_equal=True, cpu_prediction_candidate_fallback_and_ids_equal=True,
            primary_comparison='specialized_minus_demand_opt', primary_latency='actual_trial_wall_ms',
            faster_than_fair_lru_with_ci=primary['95ci'][1] < 0,
            timing_scope='actual_trial_wall_ms covers actual live.run return/local cleanup; request_ms is retained with its original internal boundary',
            event_percentile_scope='Observed event distribution; not independent request replicates',
            memory_limit_scope='13,000,000,000-byte sampled target; not instantaneous hard isolation')
        helpers._csv(out / 'summary.csv', groups)
        helpers._csv(out / 'by_request.csv', by_request)
        lines = ['# CPU专家缓存执行对照', '',
            '四组同轮60次正式请求、12组资源释放；固定5题各3轮。主比较为同缓存优化的后台预测与LRU，先请求内平均三轮，再请求等权。原生路由、生成Token及停止原因一致；两种后台预测的候选／回退／Top-6逐事件一致。', '',
            '| 方法 | 外层实际墙钟ms | 原request_ms | decode ms/Token | D2H完整准备ms | CPU RSS/PSS GiB | GPU allocated/reserved GiB | GPU采样峰值GB |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in groups:
            prepared = '未测' if row['d2h_outer_prepare_ms'] is None else f"{row['d2h_outer_prepare_ms']:.3f}"
            lines.append(f"| {LABELS[row['arm']]} | {row['actual_trial_wall_ms']:.2f} | {row['request_ms']:.2f} | {row['decode_ms_token']:.3f} | {prepared} | {row['cpu_rss_bytes']/(1<<30):.3f}/{row['cpu_pss_bytes']/(1<<30):.3f} | {row['gpu_allocated_bytes']/(1<<30):.3f}/{row['gpu_reserved_bytes']/(1<<30):.3f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
        for left, right in COMPARISONS:
            value = paired[left + '_minus_' + right]['actual_trial_wall_ms']
            lines.extend(['', f"{LABELS[left]}−{LABELS[right]}：外层实际墙钟{value['mean']:+.2f} ms，2000次请求级配对bootstrap95%区间[{value['95ci'][0]:+.2f}, {value['95ci'][1]:+.2f}] ms。"])
        lines.extend(['', '主公平比较区间上界低于0，支持本轮快于同缓存优化LRU。' if result['faster_than_fair_lru_with_ci'] else '本轮尚未证明后台预测快于同缓存优化LRU。', '',
            '外层实际墙钟和旧request_ms独立保留；不把局部cleanup、校验或返回成本从外层计时中抹去。CPU-ready仍为CPU实际收到ID，后台尾部排空计入。',
            '各组setup均核对256槽和4,429,185,024字节GPU专家payload；其他GPU占用及峰值另列，不能据此宣称总内存不增或CPU metadata为零。实际setup及metadata字段保留SHA与原值，未记录项不估填。',
            'D2H native-inner submit/wait与完整prepare边界分开；CPU需求获取墙钟不等于GPU实际等待，重叠分项不能直接相加解释端到端差值。13GB为采样目标；全部数字限于本轮测量。'])
        text = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(text)
    atomic_json(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    value = report(args.root)
    print(json.dumps({key: item for key, item in value.items() if key != 'verified'}, ensure_ascii=False))
