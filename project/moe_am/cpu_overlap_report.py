"""Read-only four-arm report for the CPU input and observation iteration.

No Torch import, worker launch, or GPU work occurs in this module. All published
measurements must belong to the current campaign's 60 sealed timing trials.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from . import cpu_fast_report as metrics

ROOT = Path('/opt/moe/data/results/deepseek_cpu_overlap_v2')
ARMS = ('demand', 'reference', 'lean', 'specialized')
LABELS = {'demand': 'LRU按需', 'reference': '上一轮专项版', 'lean': '精简Gate观测', 'specialized': '精简观测＋原生D2H'}
D2H_KEYS = ('d2h_packets', 'd2h_copy_calls', 'd2h_merged_packets',
            'd2h_fallback_packets', 'd2h_logical_vectors')
OPTIONAL_KEYS = (*D2H_KEYS, 'd2h_submit_ms', 'd2h_wait_ms',
                 'd2h_copy_calls_per_decode', 'd2h_logical_vectors_per_decode', 'd2h_outer_prepare_ms')


def _optional_mean(rows, key):
    values = [row.get(key) for row in rows]
    return statistics.mean(values) if values and all(v is not None for v in values) else None


def _prediction_signature(path, steps, mode):
    with gzip.open(path, 'rt') as stream:
        detail = json.load(stream)
    events = detail['prediction_events']
    if mode == 'demand':
        if events:
            raise ValueError('Demand arm executed predictions')
        return None
    expected = {(step, layer) for step in range(steps) for layer in range(2, 27)}
    result = {}
    for event in events:
        key = (event['step'], event['layer'])
        ids = event['ids']
        if key in result or key not in expected or len(ids) != 6 or len(set(ids)) != 6:
            raise ValueError('Prediction coordinates or Top6 uniqueness differ')
        if any(type(expert) is not int or not 0 <= expert < 64 for expert in ids):
            raise ValueError('Prediction expert ID is invalid')
        result[key] = (event['candidate'], event['fallback_reason'], sorted(ids))
    if set(result) != expected:
        raise ValueError('Prediction physical-layer/decode coverage differs')
    return result


def _d2h(row):
    inputs = (row.get('queue') or {}).get('inputs') or {}
    result = {key: inputs.get(key) for key in D2H_KEYS}
    for key in ('worker_d2h_submit_ns', 'worker_d2h_wait_ns'):
        value = inputs.get(key)
        result['d2h_submit_ms' if key.endswith('submit_ns') else 'd2h_wait_ms'] = None if value is None else value / 1e6
    result['d2h_outer_prepare_ms'] = None if inputs.get('d2h_outer_prepare_ns') is None else inputs['d2h_outer_prepare_ns']/1e6
    result['d2h_copy_calls_per_decode'] = None if result['d2h_copy_calls'] is None else result['d2h_copy_calls'] / row['decode_steps']
    result['d2h_logical_vectors_per_decode'] = None if result['d2h_logical_vectors'] is None else result['d2h_logical_vectors'] / row['decode_steps']
    for key, value in result.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value < 0):
            raise ValueError('Invalid measured D2H counter: ' + key)
    return result


def collect(root=ROOT):
    root = Path(root)
    config_path = root / 'run_config.json'
    if not config_path.exists():
        return {'complete': False, 'missing': ['run_config.json'], 'trials': []}
    config = read_json(config_path)
    expected_ids = metrics._expected_ids()
    missing, trials, samples, verified, signatures = [], [], [], [], {}
    for arm in ARMS:
        mode = 'demand' if arm == 'demand' else 'background'
        for rnd in range(3):
            base = root / arm / 'timing' / mode / str(rnd)
            seal = base / 'release_complete.json'
            if not seal.exists():
                missing.append(str(seal.relative_to(root)))
                continue
            identity = digest({'identity': config['identity'], 'arm': arm,
                               'stage': 'timing', 'mode': mode, 'round': rnd})
            release = read_json(seal)
            group_path = base / 'complete.json'
            group = read_json(group_path)
            if (release.get('passed') is not True or release.get('identity') != identity
                    or release.get('report_sha256') != sha_file(group_path)
                    or group.get('passed') is not True or group.get('identity') != identity
                    or group.get('resources_closed') is not True or group.get('stage') != 'timing'
                    or group.get('mode') != mode or group.get('round') != rnd or group.get('requests') != 5):
                raise ValueError('Timing completion or resource seal differs: ' + str(base))
            attempt = Path(release['attempt'])
            outer, released = read_json(attempt / 'complete.json'), read_json(attempt / 'release.json')
            if (outer.get('passed') is not True or outer.get('exit_code') != 0
                    or released.get('released') is not True
                    or released.get('gpu_release', {}).get('verified') is not True
                    or not outer.get('container_id')
                    or outer['container_id'] != released.get('container_id')):
                raise ValueError('Actual container exit or owned GPU release differs')
            setup = read_json(base / 'setup.json')
            markers = sorted(base.glob('*/complete.json'))
            if len(markers) != 5:
                raise ValueError('A sealed group requires exactly five trials')
            group_ids = []
            for marker in markers:
                row, sample, receipt = metrics._load_trial(marker, setup, identity, mode, rnd)
                if row.get('execution_arm') != arm:
                    raise ValueError('Execution arm differs from its result namespace')
                signature = _prediction_signature(marker.parent / 'events.json.gz', row['decode_steps'], mode)
                if mode != 'demand':
                    rid = row['request_id']
                    if rid in signatures and signatures[rid] != signature:
                        raise ValueError('Reference and specialized prediction results differ')
                    signatures[rid] = signature
                row.update(arm=arm, **_d2h(row))
                trials.append(row)
                samples.append({'arm': arm, 'request_id': row['request_id'], 'round': rnd, **sample})
                verified.append({'arm': arm, **receipt})
                group_ids.append(row['request_id'])
            if tuple(sorted(group_ids)) != expected_ids:
                raise ValueError('Frozen five-request set differs')
    if missing:
        return {'complete': False, 'missing': missing, 'sealed_trial_count': len(trials), 'trials': []}
    if len(trials) != 60:
        raise ValueError('Exactly60 formal trials required')
    for rid in expected_ids:
        rows = [row for row in trials if row['request_id'] == rid]
        for key in ('generated_token_ids', 'stop_reason', 'native_expert_sha256'):
            if any(row[key] != rows[0][key] for row in rows[1:]):
                raise ValueError('Arms or repetitions changed native ' + key)
    return {'complete': True, 'trials': trials, 'samples': samples, 'verified': verified,
            'request_ids': expected_ids, 'config_sha256': sha_file(config_path),
            'identity': config['identity']}


def aggregate(data):
    by_request, groups = [], []
    for arm in ARMS:
        for rid in data['request_ids']:
            rows = [row for row in data['trials'] if row['arm'] == arm and row['request_id'] == rid]
            if len(rows) != 3 or {row['round'] for row in rows} != {0, 1, 2}:
                raise ValueError('Three distinct repetitions per request required')
            by_request.append({'arm': arm, 'request_id': rid,
                **{key: statistics.mean(row[key] for row in rows) for key in metrics.MEAN_KEYS},
                **{key: max(row[key] for row in rows) for key in metrics.PEAK_KEYS},
                **{key: _optional_mean(rows, key) for key in OPTIONAL_KEYS},
                'late_fraction': _optional_mean(rows, 'late_fraction')})
        rows = [row for row in by_request if row['arm'] == arm]
        group = {'arm': arm,
            **{key: statistics.mean(row[key] for row in rows) for key in metrics.MEAN_KEYS},
            **{key: max(row[key] for row in rows) for key in metrics.PEAK_KEYS},
            **{key: _optional_mean(rows, key) for key in OPTIONAL_KEYS},
            'late_fraction': _optional_mean(rows, 'late_fraction')}
        for metric in ('id_ready_ms', 'worker_ms', 'queue_ms'):
            values = [value for sample in data['samples'] if sample['arm'] == arm for value in sample[metric]]
            group[metric + '_event_mean'] = statistics.mean(values) if values else None
            for label, percentile in (('p50', .5), ('p95', .95), ('p99', .99)):
                group[metric + '_' + label] = metrics._percentile(values, percentile)
        groups.append(group)
    paired = {}
    comparisons=[('specialized', other) for other in ('demand','reference','lean')]+[('lean','reference')]
    for left_arm,other in comparisons:
        left = {row['request_id']: row for row in by_request if row['arm'] == left_arm}
        right = {row['request_id']: row for row in by_request if row['arm'] == other}
        comparison = {}
        for key in ('request_ms', 'decode_ms_token', 'prefill_ms', 'text_ready_ms', 'tail_drain_ms',
                    'decode_h2d_count', 'decode_demand_copies', 'decode_prefetch_copies',
                    'decode_h2d_stream_ms', 'decode_acquire_ms_token', *OPTIONAL_KEYS):
            if any(left[rid][key] is None or right[rid][key] is None for rid in data['request_ids']):
                comparison[key] = None
                continue
            values = [left[rid][key] - right[rid][key] for rid in data['request_ids']]
            comparison[key] = {'mean': statistics.mean(values), '95ci': metrics.paired_ci(values)}
        paired[left_arm+'_minus_' + other] = comparison
    return by_request, groups, paired


def _csv(path, rows):
    with path.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def report(root=ROOT):
    root = Path(root)
    data = collect(root)
    out = root / 'report'
    out.mkdir(parents=True, exist_ok=True)
    result = {'passed': False, 'complete': False, 'at': now(),
              'source_sha256': sha_file(__file__), 'metric_helper_sha256': sha_file(metrics.__file__)}
    if not data['complete']:
        result.update(status='incomplete', missing=data['missing'], sealed_trial_count=data.get('sealed_trial_count', 0))
        text = '# CPU后台预测输入与观测开销对照\n\n60次正式请求尚未全部封存，未发布部分均值或速度结论。\n'
    else:
        by_request, groups, paired = aggregate(data)
        delta = paired['specialized_minus_demand']['request_ms']
        result.update(passed=True, complete=True, status='measured', trials=60, release_groups=12, requests=5, rounds=3,
            identity=data['identity'], config_sha256=data['config_sha256'], groups=groups,
            paired=paired, verified=data['verified'], native_generation_and_routing_equal=True,
            cpu_prediction_candidate_fallback_and_ids_equal=True,
            faster_than_lru_with_ci=delta['95ci'][1] < 0,
            event_percentile_scope='Observed event distribution; not independent request replicates',
            memory_limit_scope='13,000,000,000-byte sampled target; not instantaneous hard isolation')
        _csv(out / 'summary.csv', groups)
        _csv(out / 'by_request.csv', by_request)
        lines = ['# CPU后台预测输入与观测开销对照', '',
            '四组同轮实测，共60次正式请求；固定5题，各3轮。先请求内平均，再对5题等权。真实路由、生成Token和停止原因一致；三种后台实现的候选、回退与预测专家集合逐事件一致。', '',
            '| 方法 | 完整请求ms | decode ms/Token | 尾排空ms | CPU ID mean/P95 ms | decode H2D次数 | GPU采样峰值GB |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for row in groups:
            prediction = '不运行' if row['id_ready_ms_event_mean'] is None else f"{row['id_ready_ms_event_mean']:.3f}/{row['id_ready_ms_p95']:.3f}"
            lines.append(f"| {LABELS[row['arm']]} | {row['request_ms']:.2f} | {row['decode_ms_token']:.3f} | {row['tail_drain_ms']:.3f} | {prediction} | {row['decode_h2d_count']:.1f} | {row['sampled_gpu_peak_bytes']/1e9:.3f} |")
        for other in ('demand', 'reference', 'lean'):
            value = paired['specialized_minus_' + other]['request_ms']
            lines.extend(['', f"专项版−{LABELS[other]}：{value['mean']:+.2f} ms，2000次请求配对bootstrap95%区间[{value['95ci'][0]:+.2f}, {value['95ci'][1]:+.2f}] ms。"])
        value=paired['lean_minus_reference']['request_ms']
        lines.extend(['',f"精简Gate观测−上一轮专项版：{value['mean']:+.2f} ms，2000次请求配对bootstrap95%区间[{value['95ci'][0]:+.2f}, {value['95ci'][1]:+.2f}] ms。"])
        lines.extend(['', '区间上界低于0，本轮支持专项版快于LRU。' if result['faster_than_lru_with_ci'] else '本轮尚未证明专项版快于LRU。', '',
            '单次预测时延从输入发布到CPU收到ID，包含排队；分位数仅描述事件分布。decode H2D区间可能重叠，不能与其他分项相加解释端到端差值。',
            '需求获取墙钟是CPU缓存入口处理／提交依赖的区间，不等同于GPU实际等待。D2H计数只使用保存的实际计数器；旧实现未计数时留空，不由77个逻辑向量推定实测拷贝次数。',
            '原生D2H的submit/wait为C++内部子区间，不能直接与Torch路径对应字段解释为全部收益；跨组可比的输入完整准备墙钟见d2h_outer_prepare_ms。',
            'CSV另含CPU RSS/PSS、pinned payload、GPU allocated/reserved及峰值；13GB是采样目标。历史准确率不作为本轮新实测。'])
        text = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(text)
    atomic_json(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    arguments = parser.parse_args()
    print(json.dumps(report(arguments.root), ensure_ascii=False))
