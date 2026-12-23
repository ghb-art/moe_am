"""Independent, read-only paired contrasts within completed CPU iterations.

No source report is rewritten. Each iteration is verified independently from
its config, summary, request CSV, and60 raw timing receipts. Contrasts use the
five request means of three repetitions; no absolute measurements are pooled
across iterations. Missing iterations (including an unrun v5) are skipped.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from .common import atomic_json, digest, now, read_json, sha_file
from .cpu_fast_report import paired_ci

DEFAULT_RUNS = {
    'v3': Path('/opt/moe/data/results/deepseek_cpu_cache_v3'),
    'v4': Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/system'),
    'v5': Path('/opt/moe/data/results/deepseek_cpu_executor_v5/system'),
}
OUTPUT = Path('/opt/moe/data/results/deepseek_cpu_borrow_v4/iteration_analysis')
METRICS = ('actual_trial_wall_ms', 'request_ms', 'decode_ms_token')
CONTRASTS = (('specialized', 'reference'), ('borrowed', 'demand'),
             ('specialized', 'demand'), ('specialized', 'demand_opt'), ('demand_opt', 'demand'))


def _owned_path(root, path):
    root, path = Path(root).resolve(), Path(path)
    if not path.is_absolute():
        path = root / path
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('Report input path escapes its iteration root')
    return path


def _finite(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('Missing numeric ' + label) from error
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError('Invalid timing value ' + label)
    return number


def _outputs(root, summary):
    """Verify supplied output SHA references, supporting the existing formats."""
    manifest = summary.get('outputs')
    if manifest is None:
        return [], False
    if isinstance(manifest, dict):
        entries = list(manifest.items())
    elif isinstance(manifest, list):
        entries = [(None, item) for item in manifest]
    else:
        raise ValueError('Unknown source output manifest format')
    checked, request_bound = [], False
    for name, value in entries:
        if isinstance(value, str):
            location, expected = name, value
        elif isinstance(value, dict):
            location = value.get('path', name)
            expected = value.get('sha256')
        else:
            raise ValueError('Invalid source output checksum entry')
        if not location or not isinstance(expected, str):
            raise ValueError('Source output path/checksum missing')
        relative = Path(location)
        if not relative.is_absolute() and len(relative.parts) == 1:
            relative = Path('report') / relative
        path = _owned_path(root, relative)
        if sha_file(path) != expected:
            raise ValueError('Source output SHA differs: ' + str(path))
        checked.append({'path': str(path), 'sha256': expected})
        request_bound |= path.resolve() == (Path(root) / 'report/by_request.csv').resolve()
    return checked, request_bound


def load_iteration(name, root):
    root = Path(root).resolve()
    summary_path, config_path, csv_path = root / 'report/summary.json', root / 'run_config.json', root / 'report/by_request.csv'
    if not summary_path.exists():
        return {'name': name, 'root': str(root), 'available': False, 'reason': 'report_not_available'}
    summary_path = _owned_path(root, summary_path)
    summary = read_json(summary_path)
    if summary.get('passed') is not True or summary.get('complete') is not True:
        return {'name': name, 'root': str(root), 'available': False, 'reason': 'report_incomplete',
                'summary_sha256': sha_file(summary_path)}
    config_path, csv_path = _owned_path(root, config_path), _owned_path(root, csv_path)
    config = read_json(config_path)
    if (not config.get('identity') or summary.get('identity') != config['identity']
            or summary.get('config_sha256') != sha_file(config_path)):
        raise ValueError('Summary config SHA or identity differs')
    helper_sha = sha_file(Path(__file__).with_name('cpu_fast_report.py'))
    if summary.get('metric_helper_sha256') not in (None, helper_sha):
        raise ValueError('Source metric helper SHA differs from the paired-bootstrap implementation')
    if any(summary.get(key) != wanted for key, wanted in (
            ('trials', 60), ('release_groups', 12), ('requests', 5), ('rounds', 3))):
        raise ValueError('Complete60-trial/12-release/5-request/3-round report required')
    checked_outputs, csv_bound = _outputs(root, summary)
    publication_path = root / 'report/publication.json'
    publication = None
    if publication_path.exists():
        publication_path = _owned_path(root, publication_path)
        proof = read_json(publication_path)
        if proof.get('passed') is not True or proof.get('summary_sha256') != sha_file(summary_path):
            raise ValueError('Source summary publication SHA differs')
        publication = {'path': str(publication_path), 'sha256': sha_file(publication_path)}
    arms = tuple(row['arm'] for row in summary['groups'])
    if len(arms) != 4 or len(set(arms)) != 4:
        raise ValueError('Four distinct source arms required')
    mode_by_arm = config.get('mode_by_arm')
    if not isinstance(mode_by_arm, dict) or set(mode_by_arm) != set(arms):
        raise ValueError('Source arm/mode map differs')
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    table = {}
    for row in rows:
        key = row['arm'], row['request_id']
        if key in table or key[0] not in arms:
            raise ValueError('Duplicate or foreign request-mean row')
        table[key] = {metric: _finite(row.get(metric), metric) for metric in METRICS}
    ids = tuple(sorted({rid for arm, rid in table}))
    if len(ids) != 5 or set(table) != {(arm, rid) for arm in arms for rid in ids}:
        raise ValueError('Same five requests must occur once in every arm')
    verified = summary.get('verified')
    if not isinstance(verified, list) or len(verified) != 60:
        raise ValueError('Sixty source raw-trial SHA receipts required')
    raw = {}
    for receipt in verified:
        path = _owned_path(root, receipt['trial'])
        if sha_file(path) != receipt.get('trial_sha256'):
            raise ValueError('Raw trial SHA differs')
        trial = read_json(path)
        parts = path.relative_to(root).parts
        arm, rid = receipt['arm'], trial['request_id']
        if (len(parts) != 6 or parts[:3] != (arm, 'timing', mode_by_arm[arm])
                or parts[4] != rid.replace(':', '_') or parts[5] != 'trial.json'
                or trial.get('execution_arm') != arm or trial.get('mode') != mode_by_arm[arm]):
            raise ValueError('Raw trial path/arm/mode/request coordinates differ')
        rnd = int(parts[3])
        if rnd not in (0, 1, 2) or (arm, rid, rnd) in raw or (arm, rid) not in table:
            raise ValueError('Raw timing repetition differs')
        marker = read_json(path.parent / 'complete.json')
        group_identity = digest({'identity': config['identity'], 'arm': arm,
                                 'stage': 'timing', 'mode': mode_by_arm[arm], 'round': rnd})
        if (marker.get('passed') is not True or marker.get('identity') != group_identity
                or marker.get('id') != rid or marker.get('trial_sha256') != receipt['trial_sha256']):
            raise ValueError('Raw per-request completion receipt differs')
        events = _owned_path(root, receipt['events'])
        if (events != path.parent / 'events.json.gz' or sha_file(events) != receipt.get('events_sha256')
                or marker.get('events_sha256') != receipt['events_sha256']):
            raise ValueError('Raw event SHA or path differs')
        if type(trial.get('decode_steps')) is not int or trial['decode_steps'] < 1:
            raise ValueError('Raw timing must contain real decode')
        metrics = {metric: (_finite(trial.get(metric), metric) if metric != 'decode_ms_token'
                            else _finite(trial.get('decode_ms'), 'decode_ms') / trial['decode_steps'])
                   for metric in METRICS}
        raw[arm, rid, rnd] = metrics
    for (arm, rid), row in table.items():
        for metric in METRICS:
            mean = statistics.mean(raw[arm, rid, rnd][metric] for rnd in range(3))
            if not math.isclose(row[metric], mean, rel_tol=1e-10, abs_tol=1e-7):
                raise ValueError('Request CSV is not the actual three-round mean: ' + metric)
    contrasts = {}
    for left, right in CONTRASTS:
        if left not in arms or right not in arms:
            continue
        values = {}
        for metric in METRICS:
            differences = [table[left, rid][metric] - table[right, rid][metric] for rid in ids]
            values[metric] = {'mean': statistics.mean(differences), '95ci': paired_ci(differences),
                              'request_differences': dict(zip(ids, differences))}
        contrasts[left + '_minus_' + right] = values
    interactions = {}
    for control, label in (('demand_native', 'native_submission'), ('demand_opt', 'shared_cache_optimization')):
        if not {'specialized', 'reference', 'demand', control}.issubset(arms):
            continue
        metrics = {}
        for metric in METRICS:
            differences = [(table['specialized', rid][metric] - table['reference', rid][metric])
                           - (table[control, rid][metric] - table['demand', rid][metric]) for rid in ids]
            metrics[metric] = {'mean': statistics.mean(differences), '95ci': paired_ci(differences),
                               'request_differences': dict(zip(ids, differences))}
        interactions[label] = {'formula': '(specialized-reference)-(' + control + '-demand)',
                               'metrics': metrics}
    return {'name': name, 'root': str(root), 'available': True, 'identity': config['identity'],
            'summary_sha256': sha_file(summary_path), 'config_sha256': sha_file(config_path),
            'by_request_sha256': sha_file(csv_path), 'source_csv_checksum_manifest_present': csv_bound,
            'source_outputs_checked': checked_outputs, 'publication': publication,
            'raw_trial_receipts_checked': 60, 'raw_event_hashes_checked': 60,
            'raw_manifest_sha256': digest(verified), 'request_means_reproduced_from_three_rounds': True,
            'request_ids': ids, 'contrasts': contrasts, 'interactions': interactions}


def analyze(runs):
    return {'passed': True, 'at': now(), 'source_sha256': sha_file(__file__),
            'bootstrap_helper_sha256': sha_file(Path(__file__).with_name('cpu_fast_report.py')),
            'iterations': [load_iteration(name, root) for name, root in runs.items()],
            'cross_iteration_statistics_performed': False,
            'scope': 'Each iteration independently: three rounds averaged per request, five requests equally weighted,2000 paired bootstrap draws. Missing reports skipped.'}


def report(runs=None, output=OUTPUT, *, budget_check=None):
    result = analyze(DEFAULT_RUNS if runs is None else runs)
    if budget_check is None:
        from .cpu_borrow_system import space
        budget_check = space
    budget_check(1 << 20)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lines = ['# CPU迭代的补充配对分析', '',
             '各轮独立使用同5请求的三轮均值，执行2000次请求级配对bootstrap；不跨轮合并绝对耗时，也不相加各组件区间端点。', '',
             '| 轮次 | 对比 | 外层实际墙钟差ms | 95%区间ms | 原request_ms差 | decode ms/Token差 |',
             '|---|---|---:|---:|---:|---:|']
    for iteration in result['iterations']:
        if not iteration['available']:
            lines.append(f"| {iteration['name']} | 未纳入：{iteration['reason']} | — | — | — | — |")
            continue
        for name, values in iteration['contrasts'].items():
            wall = values['actual_trial_wall_ms']
            lines.append(f"| {iteration['name']} | {name} | {wall['mean']:+.3f} | [{wall['95ci'][0]:+.3f}, {wall['95ci'][1]:+.3f}] | {values['request_ms']['mean']:+.3f} | {values['decode_ms_token']['mean']:+.3f} |")
        for interaction in iteration['interactions'].values():
            values = interaction['metrics']; wall = values['actual_trial_wall_ms']
            lines.append(f"| {iteration['name']} | 交互：{interaction['formula']} | {wall['mean']:+.3f} | [{wall['95ci'][0]:+.3f}, {wall['95ci'][1]:+.3f}] | {values['request_ms']['mean']:+.3f} | {values['decode_ms_token']['mean']:+.3f} |")
    lines.extend(['', '配置、summary身份与SHA、可用输出manifest/publication及60份原始trial/event收据均检查；CSV三轮均值还与原始trial逐请求重算一致。缺失轮次跳过，不补零，不启动补跑。',
                  '交互项先在每个请求内计算两种改善的差，再配对重采样；不会相减区间端点。它描述后台相对公共优化的改善差异，不单独证明因果路径。',
                  '原报告未附CSV输出SHA时，明确标注；本分析计算其SHA并从原始三轮记录复核。这里只补统计对比，不修改原报告、预测质量或性能测量。'])
    atomic_json(output / 'summary.json', result)
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='append', metavar='NAME=ROOT')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    selected = DEFAULT_RUNS if not args.run else dict(value.split('=', 1) for value in args.run)
    print(json.dumps(report(selected, args.output), ensure_ascii=False))
